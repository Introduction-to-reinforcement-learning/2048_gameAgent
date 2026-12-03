from agents.afterstate_cnn_agent import AfterstateCNNAgent
from agents.base_agent import read_checkpoint
from agents.dqn_agent import DQNAgent
from agents.ntuple_dqn_agent import NTupleDQNAgent
from agents.reinforce_agent import ReinforceAgent
from agents.student_agent import StudentAgent
from agents.td_agent import TDAfterstateAgent
from settings import Config

# STUDENT EDIT E4: Edit StudentAgent directly or register a new class here.
AGENTS = {"dqn": DQNAgent, "reinforce": ReinforceAgent, "student": StudentAgent,
          "td_afterstate": TDAfterstateAgent, "afterstate_cnn": AfterstateCNNAgent,
          "ntuple_dqn": NTupleDQNAgent}


def create_agent(config):
    if config.algorithm not in AGENTS:
        raise ValueError(f"Unknown algorithm {config.algorithm}; available options: {list(AGENTS)}")
    return AGENTS[config.algorithm](config)


def load_agent(path, device="cpu"):
    payload = read_checkpoint(path)
    config = Config(**{**payload["config"], "device": device}).validate()
    del payload  # release this copy before agent.load() reads the file again (large n-tuple tables)
    agent = create_agent(config)
    agent.load(path)
    return agent
