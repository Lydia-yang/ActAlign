"""
Framework factory utilities.
Automatically builds registered framework implementations
based on configuration.

Each framework module (e.g., M1.py, QwenFast.py) should register itself:
    from starVLA.model.framework.framework_registry import FRAMEWORK_REGISTRY

    @FRAMEWORK_REGISTRY.register("InternVLA-M1")
    def build_model_framework(config):
        return InternVLA_M1(config=config)
"""

import pkgutil
import importlib
from starVLA.model.tools import FRAMEWORK_REGISTRY

from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

try:
    pkg_path = __path__
except NameError:
    pkg_path = None

# Auto-import all framework submodules to trigger registration
if pkg_path is not None:
    try:
        for _, module_name, _ in pkgutil.iter_modules(pkg_path):
            importlib.import_module(f"{__name__}.{module_name}")
    except Exception as e:
        logger.warning(f"Warning: Failed to auto-import framework submodules: {e}")
        
def build_framework(cfg):
    """
    Build a framework model from config.
    Args:
        cfg: Config object (OmegaConf / namespace) containing:
             cfg.framework.name: Identifier string (e.g. "InternVLA-M1")
    Returns:
        nn.Module: Instantiated framework model.
    """

    if not hasattr(cfg.framework, "name"): 
        cfg.framework.name = cfg.framework.framework_py  # Backward compatibility for legacy config yaml
        
    if cfg.framework.name == "QwenOFT":
        from starVLA.model.framework.QwenOFT import Qwenvl_OFT
        return Qwenvl_OFT(cfg)
    elif cfg.framework.name == "QwenFast":
        from starVLA.model.framework.QwenFast import Qwenvl_Fast
        return Qwenvl_Fast(cfg)
    elif cfg.framework.name == "QwenPI":
        from starVLA.model.framework.QwenPI import Qwen_PI
        return Qwen_PI(cfg)
    elif cfg.framework.name == "NeuroVLA":
        from starVLA.model.framework.NeuroVLA import NeuroVLA
        return NeuroVLA(cfg)
    elif cfg.framework.name == "QwenGR00T":
        from starVLA.model.framework.QwenGR00T import Qwen_GR00T
        return Qwen_GR00T(cfg)
    elif cfg.framework.name == "QwenFGR00T":
        from starVLA.model.framework.QwenGR00TFrequency import Qwen_FGR00T
        return Qwen_FGR00T(cfg)
    elif cfg.framework.name == "QwenGR00TAction":
        from starVLA.model.framework.QwenGR00TAction import Qwen_GR00T_Action
        return Qwen_GR00T_Action(cfg)
    elif cfg.framework.name == "QwenGR00TActionToken":
        from starVLA.model.framework.QwenGR00TActionToken import Qwen_GR00T_ActionToken
        return Qwen_GR00T_ActionToken(cfg)
    elif cfg.framework.name == "QwenGR00TAToken":
        from starVLA.model.framework.QwenGR00TAToken import Qwen_GR00T_AToken
        return Qwen_GR00T_AToken(cfg)
    elif cfg.framework.name == "QwenGR00TDifAction":
        from starVLA.model.framework.QwenGR00TDifAction import Qwen_GR00T_DifAction
        return Qwen_GR00T_DifAction(cfg)
    elif cfg.framework.name == "QwenGR00TActionOne":
        from starVLA.model.framework.QwenGR00TActionOne import Qwen_GR00T_Action_One
        return Qwen_GR00T_Action_One(cfg)
    elif cfg.framework.name == "QwenGR00TActionOneDif":
        from starVLA.model.framework.QwenGR00TActionOneDif import Qwen_GR00T_Action_OneDif
        return Qwen_GR00T_Action_OneDif(cfg)
    elif cfg.framework.name == "QwenGR00TActionPool":
        from starVLA.model.framework.QwenGR00TActionPool import Qwen_GR00T_Action_Pool
        return Qwen_GR00T_Action_Pool(cfg)
    elif cfg.framework.name == "QwenPIDifAction":
        from starVLA.model.framework.QwenPIDifAction import Qwen_PI_DifAction
        return Qwen_PI_DifAction(cfg)

    # auto detect from registry
    framework_id = cfg.framework.name
    if framework_id not in FRAMEWORK_REGISTRY._registry:
        raise NotImplementedError(f"Framework {cfg.framework.name} is not implemented. Plz, python yourframework_py to specify framework module.")
    
    MODLE_CLASS = FRAMEWORK_REGISTRY[framework_id]
    return MODLE_CLASS(cfg)

__all__ = ["build_framework", "FRAMEWORK_REGISTRY"]
