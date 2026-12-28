# khr_rl_sample
Reinforcement Learning sample for Kondo's KHR-3HV robot
Based on code by Taishi Kataoka.

khr_{train,eval,env}.py                Baseline setting for KHR-3HV walking
khr_play.py                            Drive the trained robot by joystick or cursor keys (L key: start/stop CSV logging)
plot_log.py                            Plot joint position and velocity from the CSV log
gwalk_{train,eval,env}.py              Use Unitree Go2(Quadraped) RL setting
kwalk_{train,eval,env}.py              To check RL rewards
khrbase_{train,eval,env,joystick}.py   Kataoka's learning