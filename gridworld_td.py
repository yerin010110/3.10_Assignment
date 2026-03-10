import argparse
import random
from typing import List, Tuple, Set, Optional

try:
    import pygame
except Exception:
    pygame = None


State = Tuple[int, int]


class GridWorld:
    def __init__(self, size: int = 4, start: Tuple[int, int] = (0, 0), goal: Tuple[int, int] = (3, 3)):
        self.size = size
        self.start = start
        self.goal = goal
        self.walls: Set[State] = set()
        self.agent_pos = start

    def reset(self) -> State:
        all_cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        candidates = [cell for cell in all_cells if cell not in (self.start, self.goal)]
        wall_count = random.choice([2, 3])
        self.walls = set(random.sample(candidates, wall_count))
        self.agent_pos = self.start
        return self.agent_pos

    def next_state(self, state: State, action: int) -> State:
        r, c = state
        if action == 0:  # left
            nr, nc = r, c - 1
        elif action == 1:  # up
            nr, nc = r - 1, c
        elif action == 2:  # right
            nr, nc = r, c + 1
        elif action == 3:  # down
            nr, nc = r + 1, c
        else:
            raise ValueError("Action must be 0,1,2,3")

        # Check bounds
        if nr < 0 or nr >= self.size or nc < 0 or nc >= self.size:
            nr, nc = r, c

        # Check wall
        if (nr, nc) in self.walls:
            nr, nc = r, c

        return nr, nc

    def step(self, action: int) -> Tuple[State, int, bool]:
        self.agent_pos = self.next_state(self.agent_pos, action)
        reward = -1
        done = self.agent_pos == self.goal
        return self.agent_pos, reward, done

    def render(self, agent_pos: Optional[State] = None) -> str:
        if agent_pos is None:
            agent_pos = self.agent_pos
        rows = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                pos = (r, c)
                if pos == agent_pos:
                    row.append("A")
                elif pos == self.start:
                    row.append("S")
                elif pos == self.goal:
                    row.append("G")
                elif pos in self.walls:
                    row.append("#")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)


def td_learning(
    env: GridWorld,
    episodes: int = 5000,
    alpha: float = 0.1,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    max_steps: int = 100,
    render_episodes: int = 0,
) -> Tuple[List[List[float]], List[int]]:
    V = [[0.0 for _ in range(env.size)] for _ in range(env.size)]
    episode_returns: List[int] = []

    for ep in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        total_reward = 0

        if ep < render_episodes:
            print(f"\nEpisode {ep + 1} start")
            print(env.render(state))

        while not done:
            r, c = state
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                best = []
                for a in range(4):
                    nr, nc = env.next_state(state, a)
                    best.append((V[nr][nc], a))
                _, action = max(best, key=lambda x: x[0])

            next_state, reward, done = env.step(action)
            nr, nc = next_state

            td_target = reward + gamma * V[nr][nc]
            td_error = td_target - V[r][c]
            V[r][c] += alpha * td_error

            state = next_state
            steps += 1
            total_reward += reward

            if ep < render_episodes:
                print(f"\nStep {steps}, action {action}, reward {reward}")
                print(env.render(state))

            if steps >= max_steps:
                # Prevent infinite loops in unsolvable wall layouts
                break

        episode_returns.append(total_reward)

    return V, episode_returns


def print_values(V: List[List[float]]):
    for row in V:
        print("\t".join(f"{v:7.2f}" for v in row))


def print_learning_curve(returns: List[int], window: int = 200):
    if not returns:
        return
    print("\nLearning curve (avg return per window):")
    for i in range(0, len(returns), window):
        chunk = returns[i:i + window]
        avg = sum(chunk) / len(chunk)
        print(f"Episodes {i + 1:5d}-{i + len(chunk):5d}: {avg:7.2f}")


def value_to_color(v: float) -> Tuple[int, int, int]:
    v = max(-20.0, min(0.0, v))
    ratio = (v + 20.0) / 20.0
    r = int(255 * (1 - ratio))
    g = int(255 * ratio)
    return (r, g, 120)


def draw_grid(screen, env: GridWorld, values: List[List[float]], font, cell: int):
    white = (255, 255, 255)
    black = (0, 0, 0)
    red = (220, 50, 50)
    green = (50, 200, 50)

    screen.fill(white)

    for r in range(env.size):
        for c in range(env.size):
            val = values[r][c]
            color = value_to_color(val)
            rect = pygame.Rect(c * cell, r * cell, cell, cell)
            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, black, rect, 2)
            text = font.render(f"{val:.1f}", True, black)
            screen.blit(text, (c * cell + 8, r * cell + 8))

    for (r, c) in env.walls:
        rect = pygame.Rect(c * cell, r * cell, cell, cell)
        pygame.draw.rect(screen, black, rect)

    # goal
    pygame.draw.rect(
        screen,
        green,
        (env.goal[1] * cell + 18, env.goal[0] * cell + 18, cell - 36, cell - 36),
    )

    # agent
    pygame.draw.circle(
        screen,
        red,
        (env.agent_pos[1] * cell + cell // 2, env.agent_pos[0] * cell + cell // 2),
        cell // 4,
    )

    pygame.display.update()


def run_pygame_visualization(
    episodes: int = 300,
    alpha: float = 0.1,
    gamma: float = 0.9,
    epsilon: float = 0.2,
    max_steps: int = 100,
    fps: int = 6,
):
    if pygame is None:
        raise RuntimeError("pygame is not installed. Run: pip install pygame")

    pygame.init()
    cell = 120
    size = 4
    width = cell * size
    height = cell * size
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("GridWorld TD Learning")
    font = pygame.font.SysFont("arial", 20)
    clock = pygame.time.Clock()

    env = GridWorld(size=size, start=(0, 0), goal=(3, 3))
    values: List[List[float]] = [[0.0 for _ in range(size)] for _ in range(size)]

    for _ in range(episodes):
        state = env.reset()
        done = False
        steps = 0

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            r, c = state
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                best = []
                for a in range(4):
                    nr, nc = env.next_state(state, a)
                    best.append((values[nr][nc], a))
                _, action = max(best, key=lambda x: x[0])

            next_state, reward, done = env.step(action)
            nr, nc = next_state
            td_target = reward + gamma * values[nr][nc]
            td_error = td_target - values[r][c]
            values[r][c] += alpha * td_error

            state = next_state
            steps += 1

            draw_grid(screen, env, values, font, cell)
            clock.tick(fps)

            if steps >= max_steps:
                break

    pygame.time.wait(1000)
    pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4x4 GridWorld TD Learning")
    parser.add_argument("--mode", choices=["text", "pygame"], default="text")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--render-episodes", type=int, default=2)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=500)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    if args.mode == "pygame":
        run_pygame_visualization(
            episodes=args.episodes,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            max_steps=args.max_steps,
            fps=args.fps,
        )
        return

    env = GridWorld()
    V, returns = td_learning(
        env,
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        max_steps=args.max_steps,
        render_episodes=args.render_episodes,
    )
    print("State-Value V(s) after TD Learning:")
    print_values(V)
    print_learning_curve(returns, window=args.window)


if __name__ == "__main__":
    main()
