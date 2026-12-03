from agents.afterstate_cnn_agent import AfterstateCNNAgent
from agents.base_agent import read_checkpoint
from agents.dqn_agent import DQNAgent
from agents.ntuple_agent import (NTuple2x4x6Agent, NTuple4x6Agent, NTuple8x6Agent, NTuple8x6BTCAgent,
                                 NTuple8x6OTCAgent, NTuple8x6OTDAgent, NTuple8x6RBTC64Agent, NTuple8x6RBTCAgent,
                                 NTuple8x6RMobilityBTCAgent, NTuple8x6RRestart5BTCAgent, NTuple8x6RRestart20BTCAgent,
                                 NTuple8x6RRestart100BTCAgent, NTuple8x6RStageBTCAgent, NTuple8x6TCAgent,
                                 NTuple12x6Agent, NTuple12x6BTCAgent, NTuple12x6OTCAgent, NTuple12x6OTDAgent,
                                 NTuple12x6RBTC64Agent, NTuple12x6RBTCAgent, NTuple12x6RRestart20BTCAgent,
                                 NTuple12x6RRestart100BTCAgent, NTuple12x6TCAgent, NTupleAgent)
from agents.ntuple_dqn_agent import NTupleDQNAgent
from agents.reinforce_agent import ReinforceAgent
from agents.student_agent import StudentAgent
from agents.td_agent import TDAfterstateAgent
from settings import Config

# STUDENT EDIT E4: Edit StudentAgent directly or register a new class here.
AGENTS = {"dqn": DQNAgent, "reinforce": ReinforceAgent, "student": StudentAgent,
          "nt17x4_td0": NTupleAgent, "nt2x4_2x6s_td0": NTuple2x4x6Agent, "nt4x6s_td0": NTuple4x6Agent,
          "nt8x6s_td0": NTuple8x6Agent, "nt12x6s_td0": NTuple12x6Agent,
          "nt8x6s_tc": NTuple8x6TCAgent, "nt12x6s_tc": NTuple12x6TCAgent,
          "nt8x6s_btc": NTuple8x6BTCAgent, "nt12x6s_btc": NTuple12x6BTCAgent,
          "nt8x6rs_btc": NTuple8x6RBTCAgent, "nt12x6rs_btc": NTuple12x6RBTCAgent,
          "nt8x6rs_btc64": NTuple8x6RBTC64Agent, "nt12x6rs_btc64": NTuple12x6RBTC64Agent,
          "nt8x6rs_stage_btc": NTuple8x6RStageBTCAgent, "nt8x6rs_mobility_btc": NTuple8x6RMobilityBTCAgent,
          "nt8x6rs_restart100_btc": NTuple8x6RRestart100BTCAgent, "nt8x6rs_restart20_btc": NTuple8x6RRestart20BTCAgent,
          "nt8x6rs_restart5_btc": NTuple8x6RRestart5BTCAgent,
          "nt12x6rs_restart100_btc": NTuple12x6RRestart100BTCAgent,
          "nt12x6rs_restart20_btc": NTuple12x6RRestart20BTCAgent,
          "nt8x6s_otd80k": NTuple8x6OTDAgent, "nt12x6s_otd80k": NTuple12x6OTDAgent,
          "nt8x6s_otc80k": NTuple8x6OTCAgent, "nt12x6s_otc80k": NTuple12x6OTCAgent,
          "td_afterstate": TDAfterstateAgent, "afterstate_cnn": AfterstateCNNAgent,
          "ntuple_dqn": NTupleDQNAgent}


def create_agent(config):
    if config.algorithm not in AGENTS:
        raise ValueError(f"Unknown algorithm {config.algorithm}; available options: {list(AGENTS)}")
    return AGENTS[config.algorithm](config)


def load_agent(path, device="cpu"):
    payload = read_checkpoint(path)
    config = Config(**{**payload["config"], "device": device}).validate()
    agent = create_agent(config)
    agent.load(path)
    return agent
