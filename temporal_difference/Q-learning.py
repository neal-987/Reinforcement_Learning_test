import numpy as np
from sympy.physics.control.control_plots import plt
from tqdm import tqdm

from temporal_difference.CliffWalking import CliffWalkingEnv


class Qlearning:
    def __init__(self, ncol, nrow, epsilon, alpha, gamma, n_action=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])
        self.n_ation = n_action
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def take_action(self, state):
        return np.random.randint(self.n_ation)

    def target_action(self,state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_ation)
        else:
            return np.argmax(self.Q_table[state])

    def best_action(self, state):
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_ation)]
        for i in range(self.n_ation):
            if self.Q_table[state, i] == Q_max:
                a[i] = 1

        return a

    def update(self, s0, a0, r, s1):
        a1 = self.target_action(s1)

        td_error = r + self.gamma * self.Q_table[s1, a1] - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error


if __name__ == '__main__':

    def print_agent(agent, env, action_meaning, disaster=[], end=[]):
        for i in range(env.nrow):
            for j in range(env.ncol):
                if (i * env.ncol + j) in disaster:
                    print('****',end=' ')
                elif (i * env.ncol + j) in end:
                    print('EEEE',end=' ')
                else:
                    a = agent.best_action(i * env.ncol + j)
                    pi_str =''
                    for k in range(len(action_meaning)):
                        pi_str += action_meaning[k] if a[k]>0 else 'o'
                    print(pi_str,end=' ')
            print()


    nrow = 4
    ncol = 12
    env = CliffWalkingEnv(ncol=ncol, nrow=nrow)
    np.random.seed(0)
    epsilon = 0.1
    alpha = 0.1
    gamma = 0.9
    agent = Qlearning(ncol=ncol, nrow=nrow, epsilon=epsilon, alpha=alpha, gamma=gamma)
    num_epsiodes = 500

    return_list = []
    for i in range(10):
        with tqdm(total=int(num_epsiodes/10), desc='Iteration %d'% i) as pbar:
            for i_episode in range(int(num_epsiodes/10)):
                episode_return = 0
                state = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state=state)
                    next_state, reward, done = env.step(action=action)
                    episode_return += reward
                    agent.update(s0=state, a0=action, r=reward,s1=next_state)
                    state = next_state
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:
                    pbar.set_postfix({'episode': '%d' % (num_epsiodes / 10 * i + i_episode), 'return': '%.3f' % np.mean(return_list[-10:])})

                pbar.update(1)

    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list,return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('Q-learning on {}'.format('Cliff Walking'))
    plt.show()

    action_meaning = ['^', 'v', '<', '>']
    print('Q-learning算法最终收敛得到的策略为：')
    print_agent(agent=agent,env=env, action_meaning=action_meaning,disaster=list(range(37, 47)), end=[47])



