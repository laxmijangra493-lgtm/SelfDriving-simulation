import torch
import torch.nn as nn
from car_env import HighwayCarEnv


def build_actor() -> nn.Module:
    return nn.Sequential(
        nn.Linear(4, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 2),
        nn.Tanh(),
    )


def build_critic() -> nn.Module:
    return nn.Sequential(
        nn.Linear(4, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 1),
    )


def train(total_episodes: int = 900, batch_episodes: int = 8, save_path: str = "car_actor.pt"):
    torch.manual_seed(42)
    env = HighwayCarEnv(enforce_cruise=False)

    actor_mean = build_actor()
    log_std = nn.Parameter(torch.full((2,), -0.8))
    critic = build_critic()

    opt_actor = torch.optim.Adam(list(actor_mean.parameters()) + [log_std], lr=3e-3)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=3e-3)

    gamma = 0.99
    eps_clip = 0.2

    buf_states, buf_actions, buf_old_lp, buf_returns = [], [], [], []

    for episode in range(1, total_episodes + 1):
        s = env.reset(random_start=True)
        ep_states, ep_actions, ep_log_probs, ep_rewards = [], [], [], []
        targets_hit = 0

        for _ in range(90):
            mu = actor_mean(s)
            dist = torch.distributions.Normal(mu, torch.exp(log_std))

            a_raw = dist.sample()
            lp = dist.log_prob(a_raw).sum()

            next_s, r, reached = env.step(a_raw[0].item(), a_raw[1].item())
            if reached:
                targets_hit += 1
                env.spawn_target()
                next_s = env.get_state()

            ep_states.append(s)
            ep_actions.append(a_raw)
            ep_log_probs.append(lp.detach())
            ep_rewards.append(r)
            s = next_s

        returns, G = [], 0.0
        for r in reversed(ep_rewards):
            G = r + gamma * G
            returns.insert(0, G)

        buf_states.extend(ep_states)
        buf_actions.extend(ep_actions)
        buf_old_lp.extend(ep_log_probs)
        buf_returns.extend(returns)

        if episode % batch_episodes == 0:
            S = torch.stack(buf_states)
            A_raw = torch.stack(buf_actions)
            old_lp = torch.stack(buf_old_lp)
            R = torch.tensor(buf_returns, dtype=torch.float32)

            with torch.no_grad():
                V_old = critic(S).squeeze(-1)
            adv = (R - V_old)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            for _ in range(4):
                mu = actor_mean(S)
                dist = torch.distributions.Normal(mu, torch.exp(log_std))
                new_lp = dist.log_prob(A_raw).sum(dim=-1)

                ratio = torch.exp(new_lp - old_lp)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv
                loss_actor = -torch.min(surr1, surr2).mean()

                opt_actor.zero_grad()
                loss_actor.backward()
                opt_actor.step()

                v_pred = critic(S).squeeze(-1)
                loss_critic = nn.functional.mse_loss(v_pred, R)
                opt_critic.zero_grad()
                loss_critic.backward()
                opt_critic.step()

            buf_states.clear()
            buf_actions.clear()
            buf_old_lp.clear()
            buf_returns.clear()

        if episode % 100 == 0:
            avg_r = sum(ep_rewards) / len(ep_rewards)
            print(f"Ep {episode:3d} | Targets Hit: {targets_hit} | Avg Step Reward: {avg_r:6.2f}")

    torch.save(actor_mean.state_dict(), save_path)
    print(f"Saved trained weights to {save_path}")


if __name__ == "__main__":
    train()