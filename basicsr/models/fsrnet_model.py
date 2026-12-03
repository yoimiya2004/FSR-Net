"""Dataset-agnostic BasicSR wrapper model for FSR-Net."""
from collections import OrderedDict
import os
import torch

from basicsr.archs import build_network
from basicsr.losses.fsr_loss import FSRCompositeLoss
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger, imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class FSRNetModel(BaseModel):
    """Generic two-stage frequency-spatial dehazing model with optional EMA."""

    def __init__(self, opt):
        super().__init__(opt)

        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        load_path = self.opt.get('path', {}).get('pretrain_network_g')
        if load_path:
            param_key = self.opt['path'].get('param_key_g', 'params')
            self.load_network(self.net_g, load_path, self.opt['path'].get('strict_load_g', True), param_key)

        self.ema_decay = float(self.opt.get('train', {}).get('ema_decay', 0.0))
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            self.net_g_ema = build_network(opt['network_g']).to(self.device)
            self.copy_model(self.net_g, self.net_g_ema)
            self.net_g_ema.eval()

        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        loss_opt = train_opt.get('loss_opt', {})
        self.criterion = FSRCompositeLoss(**loss_opt).to(self.device)

        optim_opt = dict(train_opt['optim_g'])
        optim_type = optim_opt.pop('type', 'AdamW')
        if optim_type == 'AdamW':
            self.optimizer_g = torch.optim.AdamW(self.net_g.parameters(), **optim_opt)
        elif optim_type == 'Adam':
            self.optimizer_g = torch.optim.Adam(self.net_g.parameters(), **optim_opt)
        else:
            self.optimizer_g = self.get_optimizer(optim_type, self.net_g.parameters(), **optim_opt)
        self.optimizers.append(self.optimizer_g)
        self.setup_schedulers()

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        out_dict = self.net_g(self.lq)
        loss_total, loss_dict = self.criterion(out_dict, self.gt)
        loss_total.backward()
        grad_clip = float(self.opt.get('train', {}).get('grad_clip', 1.0))
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), grad_clip)
        self.optimizer_g.step()

        self.output = out_dict['output']
        self.log_dict = OrderedDict((k, float(v)) for k, v in loss_dict.items())

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        net = self.net_g_ema if hasattr(self, 'net_g_ema') else self.net_g
        net.eval()
        with torch.no_grad():
            res = net(self.lq)
            self.output = res['output'] if isinstance(res, dict) else res
        if not hasattr(self, 'net_g_ema'):
            self.net_g.train()

    def dist_validation(self, dataloader, current_iter, epoch=None, tb_logger=None, save_img=False, save_as_dir=None):
        if self.opt['rank'] == 0:
            self.nondist_validation(dataloader, current_iter, epoch, tb_logger, save_img, save_as_dir)

    def nondist_validation(self, dataloader, current_iter, epoch=None, tb_logger=None, save_img=False, save_as_dir=None):
        dataset_name = dataloader.dataset.opt['name']
        self._initialize_best_metric_results(dataset_name)
        for idx, val_data in enumerate(dataloader):
            self.feed_data(val_data)
            self.test()
            visuals = self.get_current_visuals()
            if save_img:
                img_name = os.path.splitext(os.path.basename(val_data['lq_path'][0]))[0]
                save_root = save_as_dir or self.opt['path']['visualization']
                save_path = os.path.join(save_root, dataset_name, f'{img_name}.png')
                imwrite(tensor2img([visuals['result']]), save_path)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network([self.net_g, self.net_g_ema], 'net_g', current_iter, param_key=['params', 'params_ema'])
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
