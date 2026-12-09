import gym

env = gym.make("FrozenLake-v1")
env = env.unwrapped
env.reset()
env.render()

holes = set()
ends = set()
for s in env.P:
    for a in env.P[s]:
        for s_ in env.P[s][a]:
            if s_[2] == 1.0:
                ends.add(s_[1])
            if s_[3] == True:
                holes.add(s_[1])

holes -= ends
print("冰洞的索引：",holes)
print("目标的索引：",ends)


for a in env.P[14]:
    print(env.P[14][a])

import pygame

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    pygame.time.wait(20)

env.close()