# PPO for Pharma Inventory — From Basics to Implementation

## Part 1: RL Basics (What We Already Have)

### The Core Idea

Reinforcement Learning = an **agent** observes **state**, takes an **action**, receives a **reward**, and learns which actions maximize long-term reward.

```
          observes            takes              gets
Agent  <----------  State  ---------->  Action  -------->  Reward
  |                   ^                                      |
  |                   |______________________________________|
  |                          environment updates state
  |____________________________________________________________
                    learns: "this state + this action = good/bad"
```

### How This Maps to Our Pharma Codebase

| RL Concept | Our Code (tools.py) | Example |
|---|---|---|
| **Agent** | The [rl_order_decision](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/tools.py#384-539) tool | Decides what to order |
| **State** | `[stock_ratio, expiry_ratio, demand_volatility]` | `[0.225, 0.019, 0.403]` for Metformin |
| **Action** | One of 5 choices | `DO_NOT_ORDER`, `HOLD`, `STANDARD_ORDER`, etc. |
| **Reward** | `-(W*wastage + S*shortage + C*qty)` | `-73.78` for Metformin |
| **Environment** | The inventory itself | Stock depletes daily, drugs expire, orders arrive |

**Right now**: Our "policy" is hand-coded if/else rules. It works, but it can't discover
surprising strategies or adapt to new demand patterns.

---

## Part 2: What Is PPO?

### The Problem PPO Solves

Instead of hand-coding rules, we want a **neural network** that learns the best action for
every possible state — trained by trial and error over thousands of simulated days.

```
Current (heuristic):               With PPO (learned):
                                   
  if stock < reorder_point:          state_vector ──> [Neural Network] ──> action_probabilities
      action = ORDER                    [0.225, 0.019, 0.403]             URGENT:  2%
  elif stock > demand * expiry:                                           STANDARD: 5%
      action = DO_NOT_ORDER                                               HOLD:    8%
  ...                                                                     REDUCE:  3%
                                                                          DO_NOT:  82%  <-- picks this
```

### PPO = Proximal Policy Optimization (Schulman et al., 2017)

PPO is a **policy gradient** algorithm. Here's the intuition:

1. **Policy** = a neural network that maps state → action probabilities
2. **Training** = run the agent in a simulated environment for thousands of episodes
3. **Update** = adjust neural network weights to increase probability of actions that
   got high rewards, decrease probability of actions that got low rewards
4. **"Proximal"** = PPO clips the update size so the policy doesn't change too drastically
   in one step (prevents catastrophic forgetting)

### PPO Training Loop (Simplified)

```
for episode in range(10000):
    state = env.reset()                    # Day 1, fresh inventory
    done = False
    
    while not done:
        action = policy_network(state)     # Neural net picks action
        next_state, reward, done = env.step(action)  # Simulate one day
        store(state, action, reward)       # Remember this experience
        state = next_state
    
    # After episode ends (e.g., 365 days simulated):
    update_policy_weights()                # PPO gradient update
```

After ~10,000 episodes (each simulating a year of inventory), the neural network
has seen millions of state-action-reward combinations and learned the optimal policy.

---

## Part 3: What We Need to Build

### 1. Gymnasium Environment (`PharmaInventoryEnv`)

A simulation of the pharmacy over time. Each "step" = one day:

```
Day 0:  stock=90, expiry=7d, demand=6/day
        Agent action: DO_NOT_ORDER
        
Day 1:  stock=84 (90-6), expiry=6d      <-- stock depleted by demand
        Agent action: DO_NOT_ORDER
        
Day 2:  stock=78, expiry=5d
        Agent action: DO_NOT_ORDER
        ...
        
Day 7:  stock=48, expiry=0d
        EXPIRED! Wastage = 48 units * $1.50 = $72 penalty
        Episode ends with total reward = -72
```

The environment handles:
- Daily demand (sampled from our demand_history distribution)
- Stock depletion
- Expiry countdown
- Order arrival after lead_time days
- Reward calculation

### 2. PPO Training Script

Uses `stable-baselines3` to train for ~50,000 timesteps:

```python
from stable_baselines3 import PPO
env = PharmaInventoryEnv(drug_data)
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=50000)
model.save("ppo_pharma_policy")
```

### 3. Updated [rl_order_decision](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/tools.py#384-539) Tool

Replace the if/else heuristic with the trained model:

```python
# BEFORE (heuristic):
if stock < reorder_point:
    action = "STANDARD_ORDER"

# AFTER (trained PPO):
model = PPO.load("ppo_pharma_policy")
action_idx, _ = model.predict(state_vector)
action = ACTION_NAMES[action_idx]
```

---

## Part 4: Implementation Plan

### New Files

| File | Purpose |
|---|---|
| `inventory_agent/rl/env.py` | Gymnasium environment (`PharmaInventoryEnv`) |
| `inventory_agent/rl/train.py` | Training script (train + save model) |
| `inventory_agent/rl/policy.pth` | Saved trained model weights |

### Modified Files

| File | Change |
|---|---|
| [tools.py](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/tools.py) | [rl_order_decision](file:///c:/Users/RLE2094/Desktop/deep_agentss/inventory_agent/tools.py#384-539) loads trained model instead of heuristics |
| [requirements.txt](file:///c:/Users/RLE2094/Desktop/deep_agentss/requirements.txt) | Add `stable-baselines3`, `gymnasium` |

### Training Time

- ~50,000 timesteps on CPU = **2-5 minutes** (no GPU needed)
- Trains offline, once. The saved model is then used at inference time.
- Inference (predict) = **<1ms per drug** (just a forward pass through a small neural net)

> [!IMPORTANT]
> The LLM response time (~75s) won't change. PPO only replaces the 0.001s heuristic
> with a 0.001s neural network inference. But the **decisions will be better** because
> the policy has explored thousands of scenarios the heuristics never considered.
