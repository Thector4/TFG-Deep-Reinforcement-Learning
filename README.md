\# Estudio comparativo de algoritmos de Deep Reinforcement Learning



\*\*Comparative Study of Deep Reinforcement Learning Algorithms in Different Simulation Environments\*\*



\[🇪🇸 Español](#español) · \[🇬🇧 English](#english)



\*\*Autor:\*\* Héctor Anguita  

\*\*Director:\*\* Sergio Jimeno  

\*\*Universidad San Jorge\*\* · Grado en Ingeniería Informática · Junio de 2026



\---



\# Español



\## Descripción



Proyecto de investigación y experimentación centrado en la implementación y comparación de algoritmos de \*\*Deep Reinforcement Learning (DRL)\*\* en diferentes entornos de simulación.



El trabajo estudia dos enfoques de aprendizaje por refuerzo profundo:



\- \*\*Deep Q-Network (DQN):\*\* algoritmo basado en valor (\*value-based\*), que utiliza una red neuronal para estimar el valor de las acciones.

\- \*\*Proximal Policy Optimization (PPO):\*\* algoritmo basado en política (\*policy-based\*), que optimiza la política del agente mediante actualizaciones restringidas.



Ambos algoritmos se implementaron en Python utilizando \*\*PyTorch\*\* y se evaluaron en dos entornos de Gymnasium con distinta complejidad.



El objetivo no fue únicamente conseguir que los agentes resolvieran los entornos, sino también analizar su comportamiento, estudiar el efecto de los hiperparámetros y documentar los problemas encontrados durante el desarrollo.



\## Entornos de simulación



| Entorno | Descripción | Complejidad |

|---|---|---|

| CartPole-v1 | Mantener un péndulo equilibrado sobre un carrito en movimiento. | Baja |

| LunarLander-v3 | Controlar el descenso y aterrizaje de una nave espacial. | Media-alta |



\## Resultados



Se realizaron múltiples iteraciones y ajustes de hiperparámetros para estudiar la evolución de cada algoritmo.



| Algoritmo | Entorno | Mejor media de 100 episodios | Resultado |

|---|---|---:|---|

| DQN | CartPole | 476,6 | Resuelto |

| PPO | CartPole | 477,1 | Resuelto |

| DQN | LunarLander | — | Resuelto |

| PPO | LunarLander | No alcanzó un aprendizaje estable | No resuelto |



Para considerar resuelto CartPole se utilizó el umbral de 475 puntos de media en los últimos 100 episodios. En LunarLander se utilizó un umbral de 200 puntos.



\### Gráficas de entrenamiento



\*\*DQN – CartPole\*\*



!\[DQN CartPole](resultados/dqn\_cartpole.png)



\*\*PPO – CartPole\*\*



!\[PPO CartPole](resultados/ppo\_cartpole.png)



\*\*DQN – LunarLander\*\*



!\[DQN LunarLander](resultados/dqn\_lunar.png)



\*\*PPO – LunarLander\*\*



!\[PPO LunarLander](resultados/ppo\_lunar.png)



\### Conclusiones principales



\- DQN consiguió resolver ambos entornos con una configuración relativamente sencilla.

\- PPO consiguió resolver CartPole, aunque necesitó más episodios de entrenamiento que DQN.

\- PPO no consiguió resolver LunarLander después de 18 versiones y diferentes ajustes de arquitectura, hiperparámetros y estrategias de entrenamiento.

\- En LunarLander se observaron resultados positivos puntuales durante algunas pruebas de PPO, pero no se consolidaron en un aprendizaje estable.

\- Una mayor complejidad de la red neuronal no garantizó mejores resultados. La elección de la arquitectura y los hiperparámetros dependió del entorno.



Uno de los aprendizajes más relevantes fue comprobar que el rendimiento de un algoritmo depende tanto de su naturaleza como de los detalles de implementación y de las características del entorno.



\## Organización del repositorio



```text

TFG-Deep-Reinforcement-Learning/

│

├── codigo/

│   ├── DQN Cartpole/

│   ├── DQN Lunar/

│   ├── PPO Cartpole/

│   └── PPO Lunar/

│

├── checkpoints/

│   ├── DQN Cartpole/

│   ├── DQN Lunar/

│   └── PPO Cartpole/

│

├── demostraciones/

│   ├── dqn\_final\_cartpole.py

│   ├── dqn\_final\_lunar.py

│   └── ppo\_final\_cartpole.py

│

├── memoria/

│   └── TFG\_Informatica.pdf

│

├── resultados/

│   ├── dqn\_cartpole.png

│   ├── dqn\_lunar.png

│   ├── ppo\_cartpole.png

│   └── ppo\_lunar.png

│

├── .gitignore

└── requirements.txt

```



\### Selección del código



Durante el desarrollo se implementaron y evaluaron diferentes versiones de los algoritmos, modificando arquitecturas neuronales, hiperparámetros y estrategias de entrenamiento.



Este repositorio contiene una selección de las versiones finales y de los archivos necesarios para ejecutar los cuatro experimentos principales. \*\*No se incluyen todas las iteraciones ni los archivos temporales de experimentación\*\*, ya que la evolución completa del trabajo, las pruebas realizadas y los problemas encontrados están documentados en la memoria del TFG.



Se incluyen tres modelos entrenados para reproducir las demostraciones: DQN en CartPole, DQN en LunarLander y PPO en CartPole. No se incluye un modelo exitoso de PPO para LunarLander porque no se consiguió resolver ese entorno.



\## Tecnologías utilizadas



\- Python 3.10

\- PyTorch

\- Gymnasium

\- NumPy

\- Matplotlib

\- Pandas

\- CUDA 12.8



\### Hardware de referencia



\- \*\*CPU:\*\* AMD Ryzen 9 9900X

\- \*\*GPU:\*\* NVIDIA GeForce RTX 5070 Ti (16 GB)

\- \*\*RAM:\*\* 64 GB DDR5



\## Instalación



Se recomienda utilizar Python 3.10 y un entorno virtual.



```powershell

py -3.10 -m venv .venv

.\\.venv\\Scripts\\Activate.ps1



python -m pip install --upgrade pip

pip install -r requirements.txt

```



La configuración de dependencias del repositorio utiliza una versión nightly de PyTorch con CUDA 12.8. La ejecución con GPU se ha comprobado en una NVIDIA RTX 5070 Ti.



\## Ejecutar las demostraciones



Las demostraciones utilizan los modelos entrenados incluidos en `checkpoints/`.



Desde la raíz del repositorio, se pueden ejecutar en PowerShell de la siguiente manera:



\*\*DQN – CartPole\*\*



```powershell

$env:PYTHONPATH = "$PWD\\codigo\\DQN Cartpole"

python .\\demostraciones\\dqn\_final\_cartpole.py

```



\*\*DQN – LunarLander\*\*



```powershell

$env:PYTHONPATH = "$PWD\\codigo\\DQN Lunar"

python .\\demostraciones\\dqn\_final\_lunar.py

```



\*\*PPO – CartPole\*\*



```powershell

$env:PYTHONPATH = "$PWD\\codigo\\PPO Cartpole"

python .\\demostraciones\\ppo\_final\_cartpole.py

```



Las demostraciones se ejecutan con renderizado visual y muestran cinco episodios.



\## Memoria del TFG



La memoria completa incluye el estado del arte, metodología, desarrollo de los algoritmos, evolución de los experimentos, resultados y conclusiones.



\[Consultar la memoria completa en PDF](memoria/TFG\_Informatica.pdf)



\---



\# English



\## Project overview



Research and experimentation project focused on implementing and comparing \*\*Deep Reinforcement Learning (DRL)\*\* algorithms across different simulation environments.



The study explores two deep reinforcement learning approaches:



\- \*\*Deep Q-Network (DQN):\*\* a value-based algorithm that uses a neural network to estimate action values.

\- \*\*Proximal Policy Optimization (PPO):\*\* a policy-based algorithm that optimizes the agent's policy through constrained updates.



Both algorithms were implemented in Python using \*\*PyTorch\*\* and evaluated in two Gymnasium environments with different levels of complexity.



The goal was not only to train agents to solve the environments, but also to analyze their behavior, study the impact of hyperparameters, and document the challenges encountered during development.



\## Simulation environments



| Environment | Description | Complexity |

|---|---|---|

| CartPole-v1 | Balance a pole attached to a moving cart. | Low |

| LunarLander-v3 | Control a spacecraft's descent and landing. | Medium-high |



\## Results



Multiple iterations and hyperparameter adjustments were carried out to study the behavior and progress of each algorithm.



| Algorithm | Environment | Best 100-episode average | Outcome |

|---|---|---:|---|

| DQN | CartPole | 476.6 | Solved |

| PPO | CartPole | 477.1 | Solved |

| DQN | LunarLander | — | Solved |

| PPO | LunarLander | No stable learning achieved | Not solved |



The success threshold was an average of 475 points over the last 100 episodes for CartPole, and 200 points for LunarLander.



\### Training graphs



\*\*DQN – CartPole\*\*



!\[DQN CartPole](resultados/dqn\_cartpole.png)



\*\*PPO – CartPole\*\*



!\[PPO CartPole](resultados/ppo\_cartpole.png)



\*\*DQN – LunarLander\*\*



!\[DQN LunarLander](resultados/dqn\_lunar.png)



\*\*PPO – LunarLander\*\*



!\[PPO LunarLander](resultados/ppo\_lunar.png)



\### Key findings



\- DQN successfully solved both environments using a relatively simple configuration.

\- PPO solved CartPole, although it required more training episodes than DQN.

\- PPO did not solve LunarLander after 18 versions involving different architectures, hyperparameters, and training strategies.

\- Some PPO LunarLander experiments achieved positive results, but these were not sustained as stable learning.

\- Increasing neural network complexity did not necessarily improve performance. Architecture and hyperparameter choices depended on the environment.



One of the main takeaways was that algorithm performance depends not only on its underlying approach, but also on implementation details and environment characteristics.



\## Repository structure



```text

TFG-Deep-Reinforcement-Learning/

│

├── codigo/

│   ├── DQN Cartpole/

│   ├── DQN Lunar/

│   ├── PPO Cartpole/

│   └── PPO Lunar/

│

├── checkpoints/

│   ├── DQN Cartpole/

│   ├── DQN Lunar/

│   └── PPO Cartpole/

│

├── demostraciones/

├── memoria/

├── resultados/

├── .gitignore

└── requirements.txt

```



\## Code selection



Throughout the project, multiple versions of the algorithms were implemented and evaluated, experimenting with neural network architectures, hyperparameters, and training strategies.



This repository contains a selection of the final versions and the files required to run the four main experiments. \*\*It does not include every experimental iteration or temporary file.\*\* The full development process, experiments, and challenges are documented in the final thesis.



Three trained models are included for demonstration purposes: DQN on CartPole, DQN on LunarLander, and PPO on CartPole. No successful PPO LunarLander model is included because the environment was not solved.



\## Technologies



\- Python 3.10

\- PyTorch

\- Gymnasium

\- NumPy

\- Matplotlib

\- Pandas

\- CUDA 12.8



\### Reference hardware



\- \*\*CPU:\*\* AMD Ryzen 9 9900X

\- \*\*GPU:\*\* NVIDIA GeForce RTX 5070 Ti (16 GB)

\- \*\*RAM:\*\* 64 GB DDR5



\## Installation



Python 3.10 and a virtual environment are recommended.



```powershell

py -3.10 -m venv .venv

.\\.venv\\Scripts\\Activate.ps1



python -m pip install --upgrade pip

pip install -r requirements.txt

```



The repository dependency configuration uses a PyTorch nightly build with CUDA 12.8. GPU execution was tested on an NVIDIA RTX 5070 Ti.



\## Running the demonstrations



The demonstrations use the trained models included in `checkpoints/`.



From the repository root, run the following commands in PowerShell:



\*\*DQN – CartPole\*\*



```powershell

$env:PYTHONPATH = "$PWD\\codigo\\DQN Cartpole"

python .\\demostraciones\\dqn\_final\_cartpole.py

```



\*\*DQN – LunarLander\*\*



```powershell

$env:PYTHONPATH = "$PWD\\codigo\\DQN Lunar"

python .\\demostraciones\\dqn\_final\_lunar.py

```



\*\*PPO – CartPole\*\*



```powershell

$env:PYTHONPATH = "$PWD\\codigo\\PPO Cartpole"

python .\\demostraciones\\ppo\_final\_cartpole.py

```



Each demonstration opens a visual simulation and runs five episodes.



\## Final thesis



The complete thesis includes the literature review, methodology, algorithm development, experimental iterations, results, and conclusions.



\[Read the complete thesis (PDF)](memoria/TFG\_Informatica.pdf)

