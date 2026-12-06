from agents.afterstate_agent import AfterstateAgent
from agents.base_agent import read_checkpoint
from agents.dqn_agent import DQNAgent
from agents.ntuple import NTupleAgent
from agents.reinforce_agent import ReinforceAgent
from agents.student_agent import StudentAgent
from settings import Config

# STUDENT EDIT E4: Edit StudentAgent directly or register a new class here.
# One class per algorithm family; the config chooses the variant (settings.py).
AGENTS = {"dqn": DQNAgent, "reinforce": ReinforceAgent, "student": StudentAgent,
          "afterstate": AfterstateAgent, "ntuple": NTupleAgent}


def create_agent(config):
    if config.algorithm not in AGENTS:
        raise ValueError(f"Unknown algorithm {config.algorithm}; available options: {list(AGENTS)}")
    return AGENTS[config.algorithm](config)


def load_agent(path, device="cpu"):
    payload = read_checkpoint(path)
    config = Config(**{**payload["config"], "device": device}).validate()
<<<<<<< HEAD
    del payload  # release this copy before agent.load() reads the file again (large n-tuple tables)
=======
    del payload  # release this copy before agent.load() reads the file again (n-tuple tables are large)
>>>>>>> main
    agent = create_agent(config)
    agent.load(path)
    return agent
