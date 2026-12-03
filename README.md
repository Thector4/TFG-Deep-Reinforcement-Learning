# Estudio comparativo de algoritmos de Deep Reinforcement Learning

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-Reinforcement%20Learning-0081A5)](https://gymnasium.farama.org/)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen)](https://github.com/Thector4/TFG-Deep-Reinforcement-Learning)

**Trabajo de Fin de Grado — Grado en Ingeniería Informática (Universidad San Jorge)**

[Español](#español) | [English](#english)

---

# Español

## Descripción

Este proyecto corresponde a mi Trabajo de Fin de Grado y consiste en un estudio comparativo de dos algoritmos de **Deep Reinforcement Learning (DRL)**: Deep Q-Network (DQN) y Proximal Policy Optimization (PPO).

El objetivo principal es implementar ambos algoritmos y evaluar su comportamiento en diferentes entornos de aprendizaje por refuerzo, analizando su capacidad de aprendizaje, estabilidad y rendimiento.

Para ello, se han realizado cuatro experimentos:

- DQN en CartPole-v1.
- DQN en LunarLander-v3.
- PPO en CartPole-v1.
- PPO en LunarLander-v3.

Los algoritmos se han implementado utilizando Python y PyTorch, y los entornos se han gestionado mediante Gymnasium.

## Resultados

A continuación se muestran las gráficas obtenidas durante los experimentos:

### DQN

**CartPole-v1**

![Resultados DQN CartPole](resultados/dqn_cartpole.png)

**LunarLander-v3**

![Resultados DQN LunarLander](resultados/dqn_lunar.png)

### PPO

**CartPole-v1**

![Resultados PPO CartPole](resultados/ppo_cartpole.png)

**LunarLander-v3**

![Resultados PPO LunarLander](resultados/ppo_lunar.png)

### Resumen de resultados

| Algoritmo | Entorno | Resultado |
|---|---|---|
| DQN | CartPole-v1 | Aprendizaje satisfactorio |
| DQN | LunarLander-v3 | Modelo entrenado y evaluado |
| PPO | CartPole-v1 | Aprendizaje satisfactorio |
| PPO | LunarLander-v3 | No se consiguió un aprendizaje estable con la configuración probada |

Los resultados muestran diferencias en el comportamiento de ambos algoritmos dependiendo de las características del entorno y de los parámetros de entrenamiento.

## Algoritmos implementados

### Deep Q-Network (DQN)

DQN es un algoritmo de aprendizaje por refuerzo basado en valores que utiliza una red neuronal para aproximar la función Q.

La implementación incorpora los siguientes mecanismos:

- **Experience Replay:** almacenamiento de experiencias para reutilizarlas durante el entrenamiento.
- **Target Network:** red objetivo para mejorar la estabilidad del aprendizaje.
- **Epsilon-Greedy:** estrategia que equilibra exploración y explotación.
- **Actualización de la red neuronal:** optimización de la estimación de los valores Q.

### Proximal Policy Optimization (PPO)

PPO es un algoritmo de aprendizaje por refuerzo basado en políticas que busca mejorar la estabilidad de las actualizaciones de la política.

La implementación trabaja con los siguientes elementos:

- **Clipped Surrogate Objective:** limita los cambios de la política durante las actualizaciones.
- **Generalized Advantage Estimation (GAE):** estimación de ventajas para mejorar el aprendizaje.
- **Redes de política y valor:** permiten estimar las acciones y el valor de los estados.
- **Minibatches y múltiples épocas:** reutilización de las experiencias recopiladas durante el entrenamiento.
- **Entropy Bonus:** favorece la exploración durante el aprendizaje.

## Tecnologías utilizadas

- **Python 3.10:** lenguaje principal del proyecto.
- **PyTorch:** implementación y entrenamiento de las redes neuronales.
- **Gymnasium:** entornos de aprendizaje por refuerzo.
- **NumPy:** operaciones numéricas.
- **Matplotlib:** generación de gráficas y visualización de resultados.
- **Pygame:** soporte de visualización de los entornos.

## Estructura del repositorio

```text
TFG-Deep-Reinforcement-Learning/
│
├── checkpoints/
│   ├── DQN Cartpole/
│   │   └── dqn_v6_EXITOSO.pth
│   ├── DQN Lunar/
│   │   └── dqn_lunar_EXITOSO.pth
│   └── PPO Cartpole/
│       └── ppo_v8_EXITOSO_20260503_124747.pth
│
├── codigo/
│   ├── DQN Cartpole/
│   │   ├── dqn_agent_v6.py
│   │   └── train_dqn_v6.py
│   │
│   ├── DQN Lunar/
│   │   ├── dqn_agent_v1.py
│   │   └── train_dqn_v1.py
│   │
│   ├── PPO Cartpole/
│   │   ├── ppo_agent_v7.py
│   │   └── train_ppo_v8.py
│   │
│   └── PPO Lunar/
│       ├── ppo_agent_v8.py
│       └── train_ppo_v8.py
│
├── demostraciones/
│   ├── dqn_final_cartpole.py
│   ├── dqn_final_lunar.py
│   └── ppo_final_cartpole.py
│
├── memoria/
│   └── TFG_Informatica.pdf
│
├── resultados/
│   ├── dqn_cartpole.png
│   ├── dqn_lunar.png
│   ├── ppo_cartpole.png
│   └── ppo_lunar.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Instalación

Se recomienda utilizar Python 3.10.

1. Clonar el repositorio:

```bash
git clone https://github.com/Thector4/TFG-Deep-Reinforcement-Learning.git
cd TFG-Deep-Reinforcement-Learning
```

2. Crear un entorno virtual:

```bash
py -3.10 -m venv .venv
```

3. Activar el entorno virtual en Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

## Ejecutar las demostraciones

El repositorio incluye tres scripts para ejecutar los modelos entrenados.

Las demostraciones deben ejecutarse desde el directorio raíz del repositorio.

### DQN — CartPole

```powershell
$env:PYTHONPATH = "$PWD\codigo\DQN Cartpole"
python .\demostraciones\dqn_final_cartpole.py
```

### DQN — LunarLander

```powershell
$env:PYTHONPATH = "$PWD\codigo\DQN Lunar"
python .\demostraciones\dqn_final_lunar.py
```

### PPO — CartPole

```powershell
$env:PYTHONPATH = "$PWD\codigo\PPO Cartpole"
python .\demostraciones\ppo_final_cartpole.py
```

## Modelos incluidos

Se incluyen los modelos entrenados seleccionados para las demostraciones:

| Algoritmo | Entorno | Archivo |
|---|---|---|
| DQN | CartPole-v1 | `dqn_v6_EXITOSO.pth` |
| DQN | LunarLander-v3 | `dqn_lunar_EXITOSO.pth` |
| PPO | CartPole-v1 | `ppo_v8_EXITOSO_20260503_124747.pth` |

Los checkpoints permiten ejecutar las demostraciones sin tener que repetir el proceso de entrenamiento.

## Documentación

El desarrollo completo, la metodología, los experimentos y el análisis de resultados se encuentran recogidos en la memoria del Trabajo de Fin de Grado.

[**Consultar memoria del TFG (PDF)**](memoria/TFG_Informatica.pdf)

## Autor

**Héctor Anguita**

Grado en Ingeniería Informática  
Universidad San Jorge

---

# English

## Description

This project is my Bachelor's Degree Final Project and consists of a comparative study of two **Deep Reinforcement Learning (DRL)** algorithms: Deep Q-Network (DQN) and Proximal Policy Optimization (PPO).

The main objective is to implement both algorithms and evaluate their behaviour in different reinforcement learning environments, analysing their learning capabilities, stability and performance.

Four experiments were carried out:

- DQN on CartPole-v1.
- DQN on LunarLander-v3.
- PPO on CartPole-v1.
- PPO on LunarLander-v3.

Both algorithms were implemented using Python and PyTorch, while Gymnasium was used to manage the reinforcement learning environments.

## Results

The following graphs show the results obtained during the experiments:

### DQN

**CartPole-v1**

![DQN CartPole results](resultados/dqn_cartpole.png)

**LunarLander-v3**

![DQN LunarLander results](resultados/dqn_lunar.png)

### PPO

**CartPole-v1**

![PPO CartPole results](resultados/ppo_cartpole.png)

**LunarLander-v3**

![PPO LunarLander results](resultados/ppo_lunar.png)

### Results summary

| Algorithm | Environment | Result |
|---|---|---|
| DQN | CartPole-v1 | Successful learning |
| DQN | LunarLander-v3 | Model trained and evaluated |
| PPO | CartPole-v1 | Successful learning |
| PPO | LunarLander-v3 | Stable learning was not achieved with the tested configuration |

The results highlight differences in the behaviour of both algorithms depending on the characteristics of the environment and the training parameters.

## Implemented algorithms

### Deep Q-Network (DQN)

DQN is a value-based reinforcement learning algorithm that uses a neural network to approximate the Q-function.

The implementation incorporates the following mechanisms:

- **Experience Replay:** stores experiences so they can be reused during training.
- **Target Network:** uses a separate target network to improve learning stability.
- **Epsilon-Greedy:** balances exploration and exploitation.
- **Neural Network Updates:** optimises the estimated Q-values.

### Proximal Policy Optimization (PPO)

PPO is a policy-based reinforcement learning algorithm designed to improve the stability of policy updates.

The implementation includes the following components:

- **Clipped Surrogate Objective:** limits policy changes during updates.
- **Generalized Advantage Estimation (GAE):** estimates advantages to improve learning.
- **Policy and Value Networks:** estimate actions and state values.
- **Minibatches and Multiple Epochs:** reuse collected experiences during training.
- **Entropy Bonus:** encourages exploration throughout the learning process.

## Technologies

- **Python 3.10:** main programming language.
- **PyTorch:** neural network implementation and training.
- **Gymnasium:** reinforcement learning environments.
- **NumPy:** numerical operations.
- **Matplotlib:** graph generation and result visualisation.
- **Pygame:** environment visualisation support.

## Repository structure

```text
TFG-Deep-Reinforcement-Learning/
│
├── checkpoints/
│   ├── DQN Cartpole/
│   │   └── dqn_v6_EXITOSO.pth
│   ├── DQN Lunar/
│   │   └── dqn_lunar_EXITOSO.pth
│   └── PPO Cartpole/
│       └── ppo_v8_EXITOSO_20260503_124747.pth
│
├── codigo/
│   ├── DQN Cartpole/
│   │   ├── dqn_agent_v6.py
│   │   └── train_dqn_v6.py
│   │
│   ├── DQN Lunar/
│   │   ├── dqn_agent_v1.py
│   │   └── train_dqn_v1.py
│   │
│   ├── PPO Cartpole/
│   │   ├── ppo_agent_v7.py
│   │   └── train_ppo_v8.py
│   │
│   └── PPO Lunar/
│       ├── ppo_agent_v8.py
│       └── train_ppo_v8.py
│
├── demostraciones/
│   ├── dqn_final_cartpole.py
│   ├── dqn_final_lunar.py
│   └── ppo_final_cartpole.py
│
├── memoria/
│   └── TFG_Informatica.pdf
│
├── resultados/
│   ├── dqn_cartpole.png
│   ├── dqn_lunar.png
│   ├── ppo_cartpole.png
│   └── ppo_lunar.png
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Python 3.10 is recommended.

1. Clone the repository:

```bash
git clone https://github.com/Thector4/TFG-Deep-Reinforcement-Learning.git
cd TFG-Deep-Reinforcement-Learning
```

2. Create a virtual environment:

```bash
py -3.10 -m venv .venv
```

3. Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the demonstrations

The repository includes three scripts to run the trained models.

All demonstrations must be executed from the repository root directory.

### DQN — CartPole

```powershell
$env:PYTHONPATH = "$PWD\codigo\DQN Cartpole"
python .\demostraciones\dqn_final_cartpole.py
```

### DQN — LunarLander

```powershell
$env:PYTHONPATH = "$PWD\codigo\DQN Lunar"
python .\demostraciones\dqn_final_lunar.py
```

### PPO — CartPole

```powershell
$env:PYTHONPATH = "$PWD\codigo\PPO Cartpole"
python .\demostraciones\ppo_final_cartpole.py
```

## Included models

The repository includes the selected trained models used in the demonstrations:

| Algorithm | Environment | File |
|---|---|---|
| DQN | CartPole-v1 | `dqn_v6_EXITOSO.pth` |
| DQN | LunarLander-v3 | `dqn_lunar_EXITOSO.pth` |
| PPO | CartPole-v1 | `ppo_v8_EXITOSO_20260503_124747.pth` |

These checkpoints allow the demonstrations to be executed without repeating the training process.

## Documentation

The complete development process, methodology, experiments and results analysis are documented in the Bachelor's Degree Final Project report.

[**View the Final Project Report (PDF)**](memoria/TFG_Informatica.pdf)

## Author

**Héctor Anguita**

Bachelor's Degree in Computer Engineering  
Universidad San Jorge
