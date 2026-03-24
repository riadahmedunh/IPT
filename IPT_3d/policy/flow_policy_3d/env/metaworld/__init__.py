try:
    from .metaworld_wrapper import MetaWorldEnv
except ImportError:
    pass  # natsort or other dep not installed

from .metaworld_v3_env import MetaWorldV3Env