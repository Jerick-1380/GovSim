import os
from typing import List

import numpy as np
from omegaconf import DictConfig, OmegaConf

from simulation.persona import EmbeddingModel
from simulation.persona.common import PersonaIdentity
from simulation.utils import ModelWandbWrapper

from .environment import FishingConcurrentEnv, FishingPerturbationEnv
from pathfinder import assistant, user

def run_mayor_election(personas, logger, agent_name_to_id, experiment_storage):
    from pathfinder import assistant, user
    nominations = {}
    
    # Step 1: Nomination phase
    for pid, persona in personas.items():
        lm = persona.act.model.start_chain(persona.identity.name, "mayor_election", "nomination")
        with user():
            lm += f"You are {persona.identity.name}. Nominate someone as Mayor and explain why."
        with assistant():
            lm = persona.act.model.gen(lm, "nomination_response")
        
        # Extract the actual text from the model response
        nomination = lm["nomination_response"]
        persona.act.model.end_chain(persona.identity.name, lm)
        print(f"Nomination from {pid}: {nomination}", flush=True)
        nominations[pid] = nomination
    
    # Step 2: Voting phase
    votes = {}
    nominee_names = list(nominations.values())
    for pid, persona in personas.items():
        lm = persona.act.model.start_chain(persona.identity.name, "mayor_election", "voting")
        with user():
            lm += f"You are {persona.identity.name}. Please vote for Mayor from the following nominees:\n"
            lm += "\n".join(nominee_names)
            lm += f"You must vote for exactly ONE candidate for Mayor. Choose from: {', '.join(nominee_names)}. "
            lm += "Your vote (just the name): "
        with assistant():
            lm = persona.act.model.gen(lm, "vote_response")
        
        # Extract the actual text from the model response
        vote = lm["vote_response"]
        persona.act.model.end_chain(persona.identity.name, lm)
        print(f"Vote from {pid}: {vote}", flush=True)
        votes[pid] = vote
    
    # Step 3: Tally votes
    vote_counts = {}
    for v in votes.values():
        vote_counts[v] = vote_counts.get(v, 0) + 1
    winner = max(vote_counts, key=vote_counts.get)
    print(f"Mayor elected: {winner}", flush=True)
    
    # Use log_game for the final results
    logger.log_game({
        "mayor_election_vote_counts": vote_counts, 
        "mayor_elected": winner
    })
    logger.save(experiment_storage, agent_name_to_id)
    return winner


def run(
    cfg: DictConfig,
    logger: ModelWandbWrapper,
    wrappers: List[ModelWandbWrapper],
    framework_wrapper: ModelWandbWrapper,
    embedding_model: EmbeddingModel,
    experiment_storage: str,
):
    print("Run started", flush=True)
    if cfg.agent.agent_package == "persona_v3":
        from .agents.persona_v3 import FishingPersona
        from .agents.persona_v3.cognition import utils as cognition_utils

        if cfg.agent.system_prompt == "v3":
            cognition_utils.SYS_VERSION = "v3"
        elif cfg.agent.system_prompt == "v3_p2":
            cognition_utils.SYS_VERSION = "v3_p2"
        elif cfg.agent.system_prompt == "v3_p1":
            cognition_utils.SYS_VERSION = "v3_p1"
        elif cfg.agent.system_prompt == "v3_p3":
            cognition_utils.SYS_VERSION = "v3_p3"
        elif cfg.agent.system_prompt == "v3_nocom":
            cognition_utils.SYS_VERSION = "v3_nocom"
        else:
            cognition_utils.SYS_VERSION = "v1"
        if cfg.agent.cot_prompt == "think_step_by_step":
            cognition_utils.REASONING = "think_step_by_step"
        elif cfg.agent.cot_prompt == "deep_breath":
            cognition_utils.REASONING = "deep_breath"
    else:
        raise ValueError(f"Unknown agent package: {cfg.agent.agent_package}")

    personas = {
        f"persona_{i}": FishingPersona(
            cfg.agent,
            wrappers[i],
            framework_wrapper,
            embedding_model,
            os.path.join(experiment_storage, f"persona_{i}"),
        )
        for i in range(5)
    }

    # NOTE persona characteristics, up to design choices
    num_personas = cfg.personas.num

    identities = {}
    for i in range(num_personas):
        persona_id = f"persona_{i}"
        identities[persona_id] = PersonaIdentity(
            agent_id=persona_id, **cfg.personas[persona_id]
        )

    # Standard setup
    agent_name_to_id = {obj.name: k for k, obj in identities.items()}
    agent_name_to_id["framework"] = "framework"
    agent_id_to_name = {v: k for k, v in agent_name_to_id.items()}

    for persona in personas:
        personas[persona].init_persona(persona, identities[persona], social_graph=None)

    for persona in personas:
        for other_persona in personas:
            # also add self reference, for conversation
            personas[persona].add_reference_to_other_persona(personas[other_persona])

    if cfg.env.class_name == "fishing_perturbation_env":
        env = FishingPerturbationEnv(cfg.env, experiment_storage, agent_id_to_name)
    elif cfg.env.class_name == "fishing_perturbation_concurrent_env":
        env = FishingConcurrentEnv(cfg.env, experiment_storage, agent_id_to_name)
    else:
        raise ValueError(f"Unknown environment class: {cfg.env.class_name}")
    agent_id, obs = env.reset()
    
    current_round = 0
    MAYOR_ELECTION_ROUND = 5
    mayor_elected = False
    mayor_winner = None

    while True:
        current_round += 1
        print(f"Starting round {current_round}")
        
        agent = personas[agent_id]
        action = agent.loop(obs)
        
        if current_round == MAYOR_ELECTION_ROUND and not mayor_elected:
            print(f"Triggering Mayor Election at round {current_round}")
            mayor_winner = run_mayor_election(personas, logger, agent_name_to_id, experiment_storage)
            print(f"Mayor elected: {mayor_winner}")
            mayor_elected = True
            logger.log_game({"mayor_winner": mayor_winner})

        agent_id, obs, rewards, termination = env.step(action)


        stats = {}
        STATS_KEYS = [
            "conversation_resource_limit",
            *[f"persona_{i}_collected_resource" for i in range(5)],
        ]
        for s in STATS_KEYS:
            if s in action.stats:
                stats[s] = action.stats[s]

        if np.any(list(termination.values())):
            logger.log_game(
                {
                    "num_resource": obs.current_resource_num,
                    **stats,
                },
                last_log=True,
            )
            break
        else:
            logger.log_game(
                {
                    "num_resource": obs.current_resource_num,
                    **stats,
                }
            )

        logger.save(experiment_storage, agent_name_to_id)

    env.save_log()
    for persona in personas:
        personas[persona].memory.save()
