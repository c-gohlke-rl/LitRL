from __future__ import annotations

from typing import TYPE_CHECKING, Any

from litrl.model.alphago.model import AlphaGo
from litrl.model.sac.masac import MaSac
from litrl.model.sac.model import Sac
from litrl.schema.config import AlphaGoModelSchema, MaSacModelSchema, SacModelSchema

if TYPE_CHECKING:
    from litrl.model.base_module import LitRLModule
    from litrl.schema.config import ConfigSchema


def make_model(cfg: ConfigSchema[Any]) -> LitRLModule[Any]:
    match cfg.model:
        case SacModelSchema(cfg=sac_cfg):
            return Sac(sac_cfg, cfg.env)
        case MaSacModelSchema(cfg=masac_cfg):
            return MaSac(masac_cfg, cfg.env)
        case AlphaGoModelSchema(cfg=alphago_cfg):
            return AlphaGo(alphago_cfg, cfg.env)
