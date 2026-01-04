import torch
from dataclasses import dataclass
from einops import rearrange
from .vit_dino import ViTModel
from render.utils import BaseModule
from typing import Optional

class DINOSingleImageTokenizer(BaseModule):
    @dataclass
    class Config(BaseModule.Config):
        hidden_size: int = 768
        num_hidden_layers: int = 12
        num_attention_heads: int = 12
        intermediate_size: int = 3072
        hidden_act: str = "gelu"
        hidden_dropout_prob: float = 0.0
        attention_probs_dropout_prob: float = 0.0
        initializer_range: float = 0.02
        layer_norm_eps: float = 1e-6
        image_size: int = 224
        patch_size: int = 16
        num_channels: int = 3
        qkv_bias: bool = True
        encoder_stride: int = 16
        enable_gradient_checkpointing: bool = False
        model_config: Optional[dict] = None  
    cfg: Config

    def configure(self) -> None:
        
        self.model = ViTModel(self.cfg)

        self.register_buffer(
            "image_mean",
            torch.as_tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.as_tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, images: torch.FloatTensor, **kwargs) -> torch.FloatTensor:
        packed = False
        if images.ndim == 4:
            packed = True
            images = images.unsqueeze(1)

        batch_size, n_input_views = images.shape[:2]
        images = (images - self.image_mean) / self.image_std
        out = self.model(
            rearrange(images, "B N C H W -> (B N) C H W"), interpolate_pos_encoding=True
        )
        local_features, global_features = out.last_hidden_state, out.pooler_output
        local_features = local_features.permute(0, 2, 1)
        local_features = rearrange(
            local_features, "(B N) Ct Nt -> B N Ct Nt", B=batch_size
        )
        if packed:
            local_features = local_features.squeeze(1)

        return local_features

    