from typing import List, Tuple
import random
import matplotlib.pyplot as plt
import numpy as np
Board = List[int]
Turn = int

np.random.seed(42)
random.seed(42)

class TicTacToe_N_K:
    def __init__(self, n: int, k: int):
        self.n = n
        self.k = k

    def reset(self) -> Board:
        return [0] * (self.n * self.n)
    
    def encode_state(self, board: Board, turn: Turn) -> Tuple[int, ...]:
        return tuple(board + [turn])
    
    def get_legal_actions(self, board:Board) -> List[int]:
        return [i for i , v in enumerate(board) if v == 0]
    
    def step(self, board: Board, turn: Turn, action: int) -> Tuple[Board, Turn, float, bool]:
        if board[action] != 0:
            raise ValueError("Invalid action: Cell is already occupied.")
        next_board = board.copy()
        next_board[action] = turn

        winner = self.check_winner(next_board)
        if winner == turn:
            return next_board, -turn, 1.0, True
        
        if all(cell != 0 for cell in next_board):
            return next_board, -turn, 0.0, True
        
        return next_board, -turn, 0.0, False
    
    def check_winner(self, board: Board) -> int:
        for r in range(self.n):
            for c in range(self.n - self.k + 1):
                first = board[r * self.n + c]
                if first == 0:
                    continue
                if all(board[r * self.n + c + i] == first for i in range(self.k)):
                    return first
        
        for c in range(self.n):
            for r in range(self.n - self.k + 1):
                first = board[r * self.n + c]
                if first == 0:
                    continue
                if all(board[(r + i) * self.n + c] == first for i in range(self.k)):
                    return first 
        for r in range(self.n - self.k + 1):
            for c in range(self.n - self.k + 1):
                first = board[r * self.n + c]
                if first == 0:
                    continue
                if all(board[(r + t) * self.n + (c + t)] == first for t in range(self.k)):
                    return first

        for r in range(self.n - self.k + 1):
            for c in range(self.k - 1, self.n):
                first = board[r*self.n + c]
                if first == 0:
                    continue
                if all(board[(r + t)*self.n + (c - t)] == first for t in range(self.k)):
                    return first
        
        return 0
    
    def print_board(self, board: Board):
        symbols = {0: '-', 1: 'X', -1: 'O'}
        for i in range(self.n):
            row = [symbols[board[i * self.n + j]] for j in range(self.n)]
            print(" ".join(row))


def update_Q_zero(Q : dict, state: Tuple[int,...], action: int, reward: float, next_state: Tuple[int, ...], legal_moves: List[int], legal_moves_next: List[int], alpha: float, gamma:float):
    if state not in Q:
        Q[state] = {a: 0.0 for a in legal_moves}
    
    if legal_moves_next:
        if next_state not in Q:
            Q[next_state] = {a: 0.0 for a in legal_moves_next}
        max_next_Q = max(Q[next_state].values())
    else:
        max_next_Q = 0.0

    Q[state][action] += alpha * (reward + gamma * max_next_Q - Q[state][action])

    return Q
    
def update_Q_random(Q : dict, state: Tuple[int,...], action: int, reward: float, next_state: Tuple[int, ...], legal_moves: List[int], legal_moves_next: List[int], alpha: float, gamma:float):
    if state not in Q:
        Q[state] = {a: random.uniform(-0.01,0.01) for a in legal_moves}
    
    if legal_moves_next:
        if next_state not in Q:
            Q[next_state] = {a: random.uniform(-0.01,0.01) for a in legal_moves_next}
        max_next_Q = max(Q[next_state].values())
    else:
        max_next_Q = 0.0
    
    
    Q[state][action] += alpha * (reward + gamma * max_next_Q - Q[state][action])

    return Q

def e_greedy_selection(Q: dict, state: Tuple[int,...], legal_moves: List[int], epsilon: float) -> int:
    # exploration
    if random.random() < epsilon:
        return random.choice(legal_moves)

    # exploitation
    state_Q = Q.get(state, {})
    max_Q = max(state_Q.get(a, 0.0) for a in legal_moves)
    best_actions = [a for a in legal_moves if state_Q.get(a, 0.0) == max_Q]
    return random.choice(best_actions)


def scheduled_epsilon(t: int, epsilon_start: float, epsilon_end: float, decay_steps: int) -> float:
    if t >= decay_steps:
        return epsilon_end
    return epsilon_start - (epsilon_start - epsilon_end) * (t / decay_steps)

# OPTION A – SELF-PLAY (shared Q-table for both players)
# ------------------------------------------------------
# - The same Q-table is used for both X and O.
# - The state always includes BOTH the board and the current turn:
#       state = encode_state(board, turn)
# - The agent chooses actions for whichever player’s turn it is.
# - This allows symmetric learning and produces a general policy
#   independent of playing first or second.
#
# OPTION B – FIXED OPPONENT (random or minimax)
# ---------------------------------------------
# - The Q-agent always plays as X, while O is external
#   (random policy or minimax opponent).
# - The state still includes turn for consistency with the project
#   requirements, but only states with turn = +1 (X to act) are
#   stored and updated in the Q-table.
# - This simplifies learning because only the agent’s decisions
#   are learned, while the opponent acts as part of the environment.
# --------------------------------*-----------------------*-----------------------*-----------------------*-----------------------*-----------------------*
def play_game_q_agent(game: TicTacToe_N_K, Q: dict, epsilon: float, games: int) -> None:
    board = game.reset()
    done = False
    count_X_wins = 0
    count_draws = 0
    count_O_wins = 0
    loss_rates = []
    episodes = []
    for i in range(games):
        board= game.reset()
        done = False
        start_turn = random.choice([1, -1])

        if start_turn == -1:
            legal_O = game.get_legal_actions(board)
            action_O = random.choice(legal_O)
            board, _, _, done = game.step(board, -1, action_O)
            if done:        #rare case where O wins on the first move, but we should count it (maybe in Generalized Tic Tac Toe)
                winner = game.check_winner(board)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                continue
            
        
        epsilon = scheduled_epsilon(i, epsilon_start=1.0, epsilon_end=0.1, decay_steps=games//2)

        while not done:
            state_X = game.encode_state(board, 1)
            legal_actions_X = game.get_legal_actions(board)
            action_X = e_greedy_selection(Q, state_X, legal_actions_X, epsilon)
            board_after_X, _, reward_X, done = game.step(board, 1, action_X)

            if done:
                legal_moves_next = []
                next_state = None
                update_Q_zero(Q, state_X, action_X, reward_X, next_state, legal_actions_X, legal_moves_next, alpha=0.1, gamma=0.9)
                winner = game.check_winner(board_after_X)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                
                break

            legal_O = game.get_legal_actions(board_after_X)
            action_O = random.choice(legal_O)
            board_after_O, turn_after_O, reward_O, done = game.step(board_after_X, -1, action_O)

            if done and reward_O == 1.0:
                #r_for_X is the reward for X after O's move, which is -1 if O wins, 0 if draw, and 0 if game continues
                r_for_X = -1.0  
                legal_next_for_X = []
                count_O_wins += 1
            elif done:
                r_for_X = 0.0
                legal_next_for_X = []
                count_draws += 1
            else:
                    r_for_X = 0.0
                    legal_next_for_X = game.get_legal_actions(board_after_O)
            
            next_state_X = game.encode_state(board_after_O, 1) if legal_next_for_X else None
            update_Q_zero(Q, state_X, action_X, r_for_X, next_state_X, legal_actions_X, legal_next_for_X, alpha=0.1, gamma=0.9)

            
            board = board_after_O
        if i % 1000 == 0 and i > 0:
            loss_rates.append(count_O_wins / (count_X_wins + count_O_wins + count_draws) if (count_X_wins + count_O_wins + count_draws) > 0 else 0)
            episodes.append(i)

        

    print(f"After {games} games: X wins: {count_X_wins}, O wins: {count_O_wins}, Draws: {count_draws}")
    plt.plot(episodes, loss_rates, label='Loss Rate (O wins)')
    plt.xlabel('Episodes')
    plt.ylabel('Loss Rate')
    plt.title('Loss Rate of Q-Learning Agent Over Time')
    plt.show()

def evaluate_q_agent(game: TicTacToe_N_K, Q: dict, games: int) -> None:
    count_X_wins = 0
    count_draws = 0
    count_O_wins = 0

    for _ in range(games):
        board = game.reset()
        done = False
        start_turn = random.choice([1, -1])

        if start_turn == -1:
            legal_O = game.get_legal_actions(board)
            action_O = random.choice(legal_O)
            board, _, _, done = game.step(board, -1, action_O)
            if done:
                winner = game.check_winner(board)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                continue
            
        while not done:
            state_X = game.encode_state(board, 1)
            legal_actions_X = game.get_legal_actions(board)
            action_X = e_greedy_selection(Q, state_X, legal_actions_X, epsilon=0.0)  # No exploration during evaluation
            board_after_X, _, reward_X, done = game.step(board, 1, action_X)

            if done:
                winner = game.check_winner(board_after_X)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                break

            legal_O = game.get_legal_actions(board_after_X)
            action_O = random.choice(legal_O)
            board_after_O, _, reward_O, done = game.step(board_after_X, -1, action_O)

            if done:
                winner = game.check_winner(board_after_O)
                if winner == 1:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                break
            
            board = board_after_O

    print(f"Evaluation after {games} episodes: X wins: {count_X_wins}, O wins: {count_O_wins}, Draws: {count_draws}")
# --------------------------------*-----------------------*-----------------------*-----------------------*-----------------------*-----------------------*

def terminal_score(game, board):
    winner = game.check_winner(board)
    if winner == -1:
        return 1.0
    if winner == 1:
        return -1.0
    if not game.get_legal_actions(board):
        return 0.0
    return None  # Game is not terminal

def alphabeta(game, board, turn, alpha, beta):
    score = terminal_score(game, board)
    if score is not None:
        return score
    
    legal = game.get_legal_actions(board)
    if turn == -1:
        value = -float('inf')
        for action in legal:
            nb = board.copy()
            nb[action] = turn
            value = max(value, alphabeta(game, nb, 1, alpha, beta))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    
    else:
        value = float('inf')
        for action in legal:
            nb = board.copy()
            nb[action] = turn
            value = min(value, alphabeta(game, nb, -1, alpha, beta))
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

def minimax_move_alphabeta(game, board, turn=-1):
    legal = game.get_legal_actions(board)
    best_score = float('-inf')
    best_actions = []
    alpha, beta = -float('inf'), float('inf')

    for action in legal:
        nb = board.copy()
        nb[action] = turn   #player O plays
        score = alphabeta(game, nb, -turn, alpha, beta)
        if score > best_score:
            best_score = score
            best_actions = [action]
            alpha = max(alpha, best_score)
        elif score == best_score:
            best_actions.append(action)

        alpha = max(alpha, best_score)

    return random.choice(best_actions)


def play_game_q_minimax_opponent(game: TicTacToe_N_K, Q: dict, epsilon: float, games: int) -> None:
    board = game.reset()
    done = False
    count_X_wins = 0
    count_draws = 0
    count_O_wins = 0
    loss_rates = []
    episodes = []
    for i in range(games):
        board= game.reset()
        done = False
        start_turn = random.choice([1, -1])

        if start_turn == -1:
            action_O = minimax_move_alphabeta(game, board, turn=-1)
            board, _, _, done = game.step(board, -1, action_O)
            if done:        #rare case where O wins on the first move, but we should count it (maybe in Generalized Tic Tac Toe)
                winner = game.check_winner(board)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                continue
            
        
        epsilon = scheduled_epsilon(i, epsilon_start=1.0, epsilon_end=0.1, decay_steps=games//2)

        while not done:
            state_X = game.encode_state(board, 1)
            legal_actions_X = game.get_legal_actions(board)
            action_X = e_greedy_selection(Q, state_X, legal_actions_X, epsilon)
            board_after_X, _, reward_X, done = game.step(board, 1, action_X)

            if done:
                legal_moves_next = []
                next_state = None
                update_Q_zero(Q, state_X, action_X, reward_X, next_state, legal_actions_X, legal_moves_next, alpha=0.1, gamma=0.9)
                winner = game.check_winner(board_after_X)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                
                break

            action_O = minimax_move_alphabeta(game, board_after_X, turn=-1)
            board_after_O, _, reward_O, done = game.step(board_after_X, -1, action_O)


            if done and reward_O == 1.0:
                #r_for_X is the reward for X after O's move, which is -1 if O wins, 0 if draw, and 0 if game continues
                r_for_X = -1.0  
                legal_next_for_X = []
                count_O_wins += 1
            elif done:
                r_for_X = 0.0
                legal_next_for_X = []
                count_draws += 1
            else:
                    r_for_X = 0.0
                    legal_next_for_X = game.get_legal_actions(board_after_O)
            
            next_state_X = game.encode_state(board_after_O, 1) if legal_next_for_X else None
            update_Q_zero(Q, state_X, action_X, r_for_X, next_state_X, legal_actions_X, legal_next_for_X, alpha=0.1, gamma=0.9)

            
            board = board_after_O
        if i % 1000 == 0 and i > 0:
            loss_rates.append(count_O_wins / (count_X_wins + count_O_wins + count_draws) if (count_X_wins + count_O_wins + count_draws) > 0 else 0)
            episodes.append(i)

        

    print(f"After {games} games: X wins: {count_X_wins}, O wins: {count_O_wins}, Draws: {count_draws}")
    plt.plot(episodes, loss_rates, label='Loss Rate (O wins)')
    plt.xlabel('Episodes')
    plt.ylabel('Loss Rate')
    plt.title('Loss Rate of Q-Learning Agent Over Time')
    plt.show()

def evaluate_q_agent_minimax_opponent(game: TicTacToe_N_K, Q: dict, games: int) -> None:
    count_X_wins = 0
    count_draws = 0
    count_O_wins = 0

    for _ in range(games):
        board = game.reset()
        done = False
        start_turn = random.choice([1, -1])

        if start_turn == -1:
            action_O = minimax_move_alphabeta(game, board, turn=-1)
            board, _, _, done = game.step(board, -1, action_O)
            if done:
                winner = game.check_winner(board)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                continue
            
        while not done:
            state_X = game.encode_state(board, 1)
            legal_actions_X = game.get_legal_actions(board)
            action_X = e_greedy_selection(Q, state_X, legal_actions_X, epsilon=0.0)  # No exploration during evaluation
            board_after_X, _, _, done = game.step(board, 1, action_X)

            if done:
                winner = game.check_winner(board_after_X)
                if winner == 1.0:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                break

            action_O = minimax_move_alphabeta(game, board_after_X, turn=-1)
            board_after_O, _, _, done = game.step(board_after_X, -1, action_O)


            if done:
                winner = game.check_winner(board_after_O)
                if winner == 1:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                break
            
            board = board_after_O

    print(f"Evaluation after {games} episodes: X wins: {count_X_wins}, O wins: {count_O_wins}, Draws: {count_draws}")


# --------------------------------*-----------------------*-----------------------*-----------------------*-----------------------*-----------------------*

def play_game_q_self_play(game: TicTacToe_N_K, Q: dict, games: int) -> None:
    count_X_wins = 0
    count_O_wins = 0
    count_draws = 0

    draw_rates = []
    episodes = []

    for i in range(games):
        board = game.reset()
        done = False
        turn = random.choice([1, -1])  # random start player

        epsilon_i = scheduled_epsilon(i, epsilon_start=1.0, epsilon_end=0.1, decay_steps=games // 2)

        while not done:
            state = game.encode_state(board, turn)
            legal = game.get_legal_actions(board)

            action = e_greedy_selection(Q, state, legal, epsilon_i)
            next_board, _, reward, done = game.step(board, turn, action)

            if done:
                update_Q_zero(Q, state, action, reward, None, legal, [], alpha=0.1, gamma=0.9)

                winner = game.check_winner(next_board)
                if winner == 1:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                break

            # non-terminal: next player to act is -turn
            next_turn = -turn
            next_state = game.encode_state(next_board, next_turn)
            legal_next = game.get_legal_actions(next_board)

            update_Q_zero(Q, state, action, reward, next_state, legal, legal_next, alpha=0.1, gamma=0.9)

            board = next_board
            turn = next_turn

        if i % 1000 == 0 and i > 0:
            total = count_X_wins + count_O_wins + count_draws
            if total > 0:
                draw_rates.append(count_draws / total)
            else:
                draw_rates.append(0)
            episodes.append(i)


    print(f"After {games} games (self-play): X wins: {count_X_wins}, O wins: {count_O_wins}, Draws: {count_draws}")
    plt.plot(episodes, draw_rates, label='Draw Rate')
    plt.xlabel('Episodes')
    plt.ylabel('Draw Rate')
    plt.title('Self-Play Draw Rate Over Time')
    plt.show()



def evaluate_self_play_q_agent(game: TicTacToe_N_K, Q: dict, games: int) -> None:
    count_X_wins = 0
    count_O_wins = 0
    count_draws = 0

    for _ in range(games):
        board = game.reset()
        done = False
        turn = random.choice([1, -1])

        while not done:
            state = game.encode_state(board, turn)
            legal = game.get_legal_actions(board)

            action = e_greedy_selection(Q, state, legal, epsilon=0.0)
            board, _, _, done = game.step(board, turn, action)

            if done:
                winner = game.check_winner(board)
                if winner == 1:
                    count_X_wins += 1
                elif winner == -1:
                    count_O_wins += 1
                else:
                    count_draws += 1
                break

            turn = -turn

    print(f"Self-play eval ({games} games): X wins: {count_X_wins}, O wins: {count_O_wins}, Draws: {count_draws}")


# -----------------------* -----------------------*-----------------------*-----------------------*-----------------------*-----------------------*
            # RUN A DEMO FOR OPPONENT RANDOM, AGENT LEARNING WITH Q-LEARNING UPDATE
# -----------------------*-----------------------*-----------------------*-----------------------*-----------------------*-----------------------*

# ------------------------*-----------------------*-----------------------*-----------------------*-----------------------*-----------------------*
            # SET PARAMETERS
n = 3
k = 3
train_games = 10000
test_games = 1000
# -----------------------*-----------------------*-----------------------*-----------------------*-----------------------*-----------------------*

game = TicTacToe_N_K(n, k)

# #Play and evaluate Q-learning agent against random opponent
Q = {}
play_game_q_agent(game, Q, epsilon=1.0, games=train_games)
evaluate_q_agent(game, Q, games=test_games)

#Play and evaluate Q-learning agent against minimax opponent
Q={}
play_game_q_minimax_opponent(game, Q, epsilon=1.0, games=train_games)
evaluate_q_agent_minimax_opponent(game, Q, games=test_games)

#Play and evaluate Q-learning agent against itself (self-play)
Q = {}
play_game_q_self_play(game, Q, games=train_games)
evaluate_self_play_q_agent(game, Q, games=test_games)