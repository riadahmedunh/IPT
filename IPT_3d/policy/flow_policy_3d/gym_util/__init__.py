try:
    from flow_policy_3d.gym_util.mjpc_wrapper import MujocoPointcloudWrapperAdroit
except ModuleNotFoundError:
    pass  # pytorch3d not installed; AdroitRunner will not be available