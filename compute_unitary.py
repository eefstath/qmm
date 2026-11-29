# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: title,tags,jupyter,-all
#     cell_metadata_json: true
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # <a id="header-title-anchor"> Quantum Markov models
# **Date**: 2023-01-25 <br>
# **Author**: Emmanouil Efstathiou <br>
# **Email**:  <br>
#
# ---
#
# **MSc**: Quantum Computing and Quantum Technologies <br>
# **University**: Demokritus University of Thrace <br>
# **Supervisor**:  <br>
#
# ---
#
# **Thesis Description**: <br>
# Quantum Markov models for choice modelling and decision making.
# Classical Markov models introduce a dynamic dimension to choice modelling by capturing the
# sequential nature of decision-making. Quantum Markov Models (QMMs) incorporate contextuality,
# superposition of preferences, interference effects, and order-dependent outcomes, features
# inadequately modelled by classical models. QMMs use superposition, entanglement, and interference
# in choice and decision processes. A quantum algorithm for QMMs will be developed and applied in
# both choice modelling and decision making.

# %% [markdown]
# <div style="background-color: #E0E0E0;
#             padding-right: 5px;
#             padding-left: 5px;
#             border-radius: 8px">
# <h5>Note</h5>
# <b><sup>[Y]</sup></b> is a placeholder for <b>references</b>

# %% [markdown]
# ## Contents
# - [Math & Probability Fundamentals](#math-and-probability-fundamentals-title-anchor)
#   - [Basic Terminology](#basic-terminology-fund-subtitle-anchor)
#   - [Markov Models](#markov-models-fund-subtitle-anchor)
#   - [Transitions](#transitions-fund-subtitle-anchor)
#   - [$n$-Step Transition](#n-step-transition-fund-subtitle-anchor)
# - [Quantum Basics](#quantum-basics-title-anchor)
#   - [Partial Measurement & Renormalization](#partial-norm-subtitle-anchor)
# - [Environment Setup](#environment-setup-title-anchor)
# - [Code Imports & Functions](#code-imports-and-functions-title-anchor)
# - [Quantum Markov Chains](#quantum-markov-chains-title-anchor)
#   - [Quantum Transitions](#quantum-transitions-subtitle-anchor)
#   - [Compute Unitary Matrix](#compute-unitary-matrix-subtitle-anchor)
# - [Examples](#examples-title-anchor)
#   - [Classical GaussianWaves Example](#classical-gaussianwaves-example-subtitle-anchor)
#   - [Quantum GaussianWaves Example](#quantum-gaussianwaves-example-subtitle-anchor)
# - [More Examples](#more-examples-title-anchor)
#   - [Classical Coin Flip Example](#classical-coin-flip-example-subtitle-anchor)
#   - [Quantum Coin Flip Example](#quantum-coin-flip-example-subtitle-anchor)
#   - [Classical Code Example](#classical-code-example-subtitle-anchor)
#   - [Quantum Code Example](#quantum-code-example-subtitle-anchor)
#   - [Quantum Pennylane Example](#quantum-pennylane-example-subtitle-anchor)
# - [Appendix](#appendix-title-anchor)
#   - [Definitions](#definitions-subtitle-anchor)
# - [References](#references-title-anchor)

# %% [markdown]
# ## <a id="math-and-probability-fundamentals-title-anchor"> Math & Probability Fundamentals

# %% [markdown]
# ### <a id="basic-terminology-fund-subtitle-anchor"> Basic Terminology
# - **Experiment** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   A trial in which a well-defined outcome is expected
# - **Outcome** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   The result of the Experiment
# - **Sample Space** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   A set of possible outcomes <br>
#   Example: For a coin toss, $S=\{H,T\}$, where (H)ead and (T)ails
# - **Theoretical Probability** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   Probability of an event on the assumption that all outcomes are equal likely to occur <br>
#   *P(event a) = Number of successful outcomes of event a / Total number of outcomes*
# - **Probablity Axioms (Kolmogorov)** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   1. Probabilities must be equal of greater than 0: $P(A) \ge 0$
#   2. When running an experiment in a sample space S, an outcome is always certain: $P(S)=1$ <br>
#      So, all possible outcomes add up to one: $P(A1)+P(A2)+...+P(An)=1$
#   3. Mutual exclusive outcomes of an experiment: <br>
#      $P(A \cap B)=0$ <br>
#      $P(A \cup B)=P(A)+P(B)$
# - **Empirical Probability** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   Probability of an event based on observed data or experimental results <br>
#   *P(event a) = Number of times event a occured / Total number of trials*
# - **Conditional Probability** <sup>[[7]](#basics-ref-anchor)</sup> <br>
#   Probability of an event occuring given a specific condition or prior knowledge of another event <br>
#   $P(B \mid A)=\frac{P(A \cap B)}{P(A)}$
#   - *Example*: In a deck of 52 cards, draw A, a red card and then B, a red card: $P(B \mid A)$ <br>
#                First red card -> $52-1=51$ total cards remaining, $26-1=25$ red cards remaining. <br>
#                $P(B \mid A)=\frac{25}{51}=0.49$ or $49$% of drawing a red card after the 1st is red. <br>
#                In other words, there is a $49$% chance of your next card to be red, only after your first <br>
#                one already is red.
#   - *More*: The intersection $P(A \cap B)=P(A)*P(B \mid A)=0.5*0.49~=0.2451$ or $24.5$% of <br>
#             getting two red cards in a row. Or, there is a $24.5$% chance of getting 2 red cards in a row <br>
#             before having drawn any cards from your deck.
# - **Law of Total Probability**<sup>[[8]](#total-prob-anchor)</sup> <br>
#   Calculates the probabiltiy of an event A, of a sample space S, by breaking S into multiple Cn, <br>
#   0-probability events. $P(A)=\sum_{k=0}^{N} P(Cn)P(A|Cn)$
# - **Chain Probability** <sup>[[9]](#chain-prob-anchor)</sup> <br>
#   The joint probability of a sequence of events can be computed by multiplying the conditional <br>
#   probabilities of each event, given the events preceding it: <br>
#   $P(A1,A2,A3)=P(A1)P(A2|A1)P(A3|A1,A2)$
# - **Stochastic Matrix (or Probability Matrix)** <br>
#   A matrix where all elements are non-negative and the sum of the elements in each row equals one.<br>
#   Each row is a *stochastic vector (or probability vector)*. <br>
#   A *stochastic vector* embodies Kolmogorov's probability axioms (see above).
# - **Odds** <sup>[[11]](#odds-anchor)</sup> <br>
#   Odds (of success) is defined as the ratio of the probability of success to the probability of failure. <br>
#   $Odds = \frac{P(success)}{P(failure)}=\frac{P(success)}{1-P(success)}$ <br>
#   - *Example:* For 80% change of rain (and 20% of not raining), the odds of rain is $Odds = \frac{0.8}{0.2}=4$ <br>
#                So its 4 times more likely to rain (4:1). If it was the other way around, <br>
#                a 20% chance of rain would be $Odds = \frac{0.2}{0.8}=0.25$ <br>
#                Putting this into perspective, when $P(success)>P(failure)$, the odds are greater than 1. <br>
#                But when $P(success)<P(failure)$, the odds are less than 1 and close to 0. <br>
#                In order to make the odds symmetrical around zero, the log-odds are used.
# - **Log-Odds**
#   Conversion to log-odds results in symmetry around zero, for easier analysis. <br>
#   - *Example:* 4:1 ratio is converted to $Log(4)=1.09$ and 0.25 ratio is converted to $Log(0.25)=-1.09$
# - **Log-Likehood-Ratio(LLR)** <sup>[[12]](#llr-anchor)</sup> <br>
#   Statistical score comparing the probabilities of an observation under two competing models: <br>
#   $LLR=log_2(\frac{P(Model_1)}{P(Model_2)})$ <br>
#   It quantifies how strongly a state trajectory favors a target Markov Model over an alternative. <br>
#   Example in *GaussianWaves* later on (and Quantum Process coming soon).
#   There are multiple helper functions that calculate it: `calc_betas`, `simulate_sequence_classical` and <br>
#   `compare_sequence_classical`. Plots done via `plot_hist`.

# %% [markdown]
# ### <a id="markov-models-fund-subtitle-anchor"> Markov Models
# A Markov Model is a probabilistic model, used to define the changes over time in a system. A **Markov Chain**
# <sup>
#   [[1]](#stochastic-model-ref-anchor)
#   [[2]](#markov-chain-ref-anchor)
#   [[3]](#markov-chain-simplified-ref-anchor)
# </sup>
# is a stochastic model where the probability of a state at time $t+1$ only depends on the state at time $t$. The states are defined by a sequence of possible probabilistic events. Markov processes are conditionally independent of the previous values of the process and, as in our case, only consider the current state. Such Markov Models Chains are called **First Order Markov Chains**.
# <sup>
#   [[3]](#markov-chain-simplified-ref-anchor)
# </sup>
# By definition:
# $$ p(q_{n}|q_{1}...q_{n-1}) = p(q_{n}|q_{n-1}) $$
# Markov Chains can be seperated into two types, based on their state space
# <sup>
#   [[2]](#markov-chain-ref-anchor)
# </sup>
# :
# - Discrete-time (DTMC): Countable or finite state space. Each step made towards the next state is a discrete measurement.
# - Continuous-time (CTMC): Uncountable or infinite state space
#
# **Chain Probability for First Order Markov Chains**<br>
# First order Markov Chains simplify the chain probability calculation of events happenning in a sequence, because each state only depends in the previous state, so:
# $P(A1,A2,A3)=P(A1)P(A2|A1)P(A3|A1,A2)=P(A1)P(A2|A1)P(A3|A2)$, which translates to:
# $$P(A0,A1,...,At)=P(A0)P(A1|A0)...P(At|At-1)$$

# %% [markdown]
# ### <a id="transitions-fund-subtitle-anchor"> Transitions
# The changes of the state of the system are called *transitions* and the matrix that describes the probabilities associated with each transition is called a **transition matrix**
# <sup>
#   [[2]](#markov-chain-ref-anchor)
# </sup>
# .
# In a transition matrix called $A$, each element $a_{ij}$ represents the probability of transitioning from state $i$ to state $j$. Given the *conditional definition* we can construct the transition matrix as follows:
# <table>
#   <tr><th>States</th><th>State 1</th><th>State 2</th><th>State n</th></tr>
#   <tr><th>State 1</th><td>$P(State_{1}|State_{1})$</td><td>$P(State_{1}|State_{2})$</td><td>$P(State_{1}|State_{n})$</td></tr>
#   <tr><th>State 2</th><td>$P(State_{2}|State_{1})$</td><td>$P(State_{2}|State_{2})$</td><td>$P(State_{2}|State_{n})$</td></tr>
#   <tr><th>State n</th><td>$P(State_{n}|State_{1})$</td><td>$P(State_{n}|State_{2})$</td><td>$P(State_{n}|State_{n})$</td></tr>
# </table>
#
# The elements of the transition matrix are non-negative and must satisfy the condition that the sum of the probabilities of all transitions out of a state must be equal to one. By definition
# : $\sum_{j=1}^{n} a_{ij} = 1$
# <sup>
#   [[3]](#markov-chain-simplified-ref-anchor)
# </sup>
# <br>
# The Markov process must also be characterized by an *initial staste* (or initial distribution) across the state space.
#
# *Example:*
# <table>
#   <tr><th>States</th><th>State 0</th><th>State 1</th><th>State 2</th></tr>
#   <tr><th>State 0</th><td>$0.6$</td><td>$0.2$</td><td>$0.2$</td></tr>
#   <tr><th>State 1</th><td>$0.3$</td><td>$0.5$</td><td>$0.2$</td></tr>
#   <tr><th>State 2</th><td>$0.4$</td><td>$0.3$</td><td>$0.3$</td></tr>
# </table>

# %% [markdown]
# ### <a id="n-step-transition-fund-subtitle-anchor"> $n$-Step Transition
# According to Chapman-Kolmogorov equation<sup>[[10]](#chapman-kolmogorov-anchor)</sup>, we can calculate the probability of transition from state $i$ to state $j$
# after $n$ steps as follows:
# $$P^n_{i \rightarrow j} = P(State_{m+n}=j|State_{m}=i)$$, where *m* is the beginning state.
# Considering the example above, to calculate the 2-step transitions of $P^2_{02}$, we can simply:
# $$P^2_{02} = \sum_{k=0}^{2}P_{0k}P_{k2} \rightarrow P^2_{02} = P_{00}P_{02} + P_{01}P_{12} +P_{02}P_{22} = 0.6*0.5+0.2*0.2+0.2*0.3 = 0.22$$
# This calculation essentialy is the row x column multiplication of the transition matrix first row x third column:
# $$ \begin{pmatrix} 0.6 & 0.2 & 0.2 \end{pmatrix} \begin{pmatrix} 0.2 \\\\ 0.2 \\\\ 0.3 \end{pmatrix} = \begin{pmatrix} 0.22 \end{pmatrix} $$
# Similarly, we can calculate other 2-step transitions like: $P^2_{12}=[0.22]$ and $P^2_{22}=[0.23]$.
# Then, we can move on to 3-step transitions like:
# $ P^3_{02} = \sum_{k=0}^{2}P_{0k}P^{2}_{k2} $, which means we can use our previous steps to calculate the next step transitions.<br>
# **In conclusion**, we can calculate all $n$-step transitions by multiplying the transition matrix by itself $n$ times.
# $$Q_{n} = P^{n} $$, where P is the one-step probability matrix, like in our example.
#
# *Example:*
# Calculate: <br>
# - $P(X_{3}=1 | X_{0}=0)$ <br>
# - $P(X_{5}=2 | X_{2}=0)$ <br>
# In both cases, we take **3 steps**, as calculated by $m-n=3-0=5-2=3$.<br>
# So, in both cases we need $P^3$ and then get the (0,1) and (0,2) entries of the matrix.
# *Skipping calculation steps*, $P^3_{01}=0.306$ and $P^3_{02}=0.222$
#
# There is a helper function that finds the t-step probability matrix: `step_transition()`.

# %% [markdown]
# ## <a id="quantum-basics-title-anchor"> Quantum Basics
#
# ### <a id="partial-norm-subtitle-anchor"> Partial Measurement & Renormalization
# - **Partial Measurement**<sup>[[13]](#qc-anchor)</sup><br>
#   Measuring some of the qubits of a multi-qubit system in the computational basis resulting in the collapsing of the qubit in a basis state.
#   Then, the part of the state that matches the result must be kept, throwing away the rest.
# - **Renormalize**<br>
#   Rescale what is left so that it is a valid state again, by dividing the terms by the square root of the addition of the remaining probabilities.<br>
#   *NOTE*: Rescale is necessary because the initial state is already normalized, having the sum of the squared prob. amplitudes equal to 1 (length).<br>
# - **Example**<br>
#   $State:\frac{1}{2}|00> + \frac{1}{2}|01> + \frac{1}{\sqrt{2}}|10>$ and $Length=1/4+1/4+1/2=1$ <br>
#   $\rightarrow$ measure first qubit that collapses to 0 <br>
#   $\rightarrow$ Filter out states that have 1 as first qubit<br>
#   $\rightarrow$ $RemainingState:\frac{1}{2}|00> + \frac{1}{2}|01>$ $\rightarrow$ $RemainingState:|0>(\frac{1}{2}0> + \frac{1}{2}|1>)$<br>
#   $\rightarrow$ $SecondQubitState:\frac{1}{2}|0> + \frac{1}{2}|1>$<br>
#   $\rightarrow$ measure probability of remaining states: $\frac{1}{4}+\frac{1}{4}$<br>
#   $\rightarrow$ divide by square root of addition of remaining probabilities: $RescaledSecondQubitState:\frac{|0> + |1>}{\sqrt{2}}$
#   Now, the state is again normalized.

# %% [markdown]
# ## <a id="environment-setup-title-anchor"> Environment Setup
# - Package Manager <br>
#   Install PIP package manager to install, update, manage 3rd party libraries <br>
#   ```$ python -m ensurepip --upgrade```
#   - pip                26.1.1
# - Environment modules <br>
#   Install these (required) environment modules <br>
#   ```$ pip install <module>```
#   - jupyterlab         4.5.7
#   - jupytext           1.19.2
#   - matplotlib         3.10.9
#   - networkx           3.6.1
#   - python-dotenv      1.2.2
#   - qiskit-aer         0.17.2
#   - qiskit-ibm-runtime 0.46.1
#   - webcolors          25.10.0
# - Connect to IBM <br>
#   Set environmenet variables <br>
#   ```$ export <env_var>=<value>```
#   - IBMQ_INSTANCE
#   - IBMQ_TOKEN

# %% [markdown]
# ## <a id="code-imports-and-functions-title-anchor"> Code Imports & Functions

# %% {"jupyter": {"source_hidden": true}}
# Imports
import os                                               # General ▼
import sys
from datetime import datetime
import numpy as np
from scipy.linalg import sqrtm
import networkx as nx                                   # Graph Options ▼
import matplotlib.pyplot as plt
import pennylane as qml                                 # Pennylane ▼
import qiskit                                           # Qiskit ▼
from qiskit import *
from qiskit_aer import *
from qiskit.visualization import plot_distribution
import qiskit_ibm_runtime
from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit.circuit.library import UnitaryGate

# %% {"jupyter": {"source_hidden": true}}
# Constants
# Colors
RED = '\033[91m'
BLUE = '\033[94m'
YELLOW = '\033[93m'
GREEN = '\033[92m'
PURPLE = '\033[95m'
RESET = '\033[0m'
# IBM Connect
IBM_NAME="ibm_cloud_name"
IBM_CHANNEL="ibm_cloud"
IBM_INSTANCE=os.environ.get('IBMQ_INSTANCE')    # Must be set in env
IBM_TOKEN=os.environ.get('IBMQ_TOKEN')          # Must be set in env

# %% {"jupyter": {"source_hidden": true}}
# Logging function
# Print (at least debug) logs
#   Args:
#       level: log level [debug, info, error]
#       rest of args: message
def print_log(level, *args):
    # Set debug mode
    # debug = True
    debug = False

    # Set timestamp format
    timestamp = datetime.now().strftime('%m-%d %H:%M:%S')

    # Set log level to uppercase
    level_upper = level.upper()

    # Set colors based on level
    if level_upper == 'DEBUG': color = PURPLE
    elif level_upper == 'WARN': color = YELLOW
    elif level_upper == 'INFO': color = BLUE
    elif level_upper == 'ERROR': color = RED
    else: print_log('ERROR', 'Invalid log level')

    # Get message
    message = ' '.join(map(str, args))
    if (level != 'debug') or (debug and level == 'debug'):
        print(f'[{timestamp}][{color}{level_upper}{RESET}]\n{message}')

    # Exit if error
    if level == 'error': sys.exit(1)

# %% {"jupyter": {"source_hidden": true}}
# Plot graph function
#   Args:
#       N: matrix with all nodes, example n=('|00⟩', '|01⟩', '|10⟩', '|11⟩')
#       E: matrix with all edges, example e=(('|00⟩', '|01⟩', 1), ('|00⟩', '|10⟩', 1))
#       title: title of the plot
#   Prints plot
def plot_graph(N, E, title):
    print_log('debug', ">>> Starting function: plot_graph")
    print_log('debug', ">>> Nodes:\n", N)
    print_log('debug', ">>> Edges:\n", E)
    print_log('debug', ">>> Title:\n", title)

    # Exit if no node exists
    if not N: print_log('error', 'No node exists')

    G = nx.DiGraph()            # Create graph
    G.add_nodes_from(N)         # Add nodes

    # pos = nx.planar_layout(G)   # Planar Layout
    # pos = nx.shell_layout(G)    # Shell Layout
    pos = nx.spring_layout(G)   # Spring Layout

    # Manipulate edges
    ext_edges=[]
    int_edges=[]
    for (u, v, w) in E:
        if u == v: int_edges.append((u, v, w))
        else:      ext_edges.append((u, v, w))

    # Draw nodes
    nx.draw(
        G, pos,
        with_labels=True,
        node_color='lightblue',
        edge_color='gray'
    )

    # Draw external edges
    print_log('debug', ">>> External edges:\n", ext_edges)
    if ext_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=ext_edges,
            edge_color='gray',
            arrows=True,
            connectionstyle='arc3, rad=0.1',
        )

    # Draw internal edges
    print_log('debug', ">>> Internal edges:\n", int_edges)
    if int_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=int_edges,
            edge_color='gray',
            connectionstyle='arc3, rad=0.2'
        )

    # Draw edge labels
    for (u, v, w) in E: G.add_edge(u, v, weight=w)
    edge_weights = nx.get_edge_attributes(G, 'weight')
    print_log('debug', ">>> Edge weights:\n", edge_weights)
    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=edge_weights,
        label_pos=0.3
    )

    # Show plot
    plt.title(title)
    plt.show()

# %% {"jupyter": {"source_hidden": true}}
# Plot histogram function
# If label1/2 and labelx/y are omitted, default values are set
# If alpha/bins are omitted, default values are set
#   Args:
#       matrix1_array:      matrix 1 array sequence
#       matrix2_array:      matrix 2 array sequence
#       label1:             label for matrix 1 sequence
#       label2:             label for matrix 2 sequence
#       alpha:              alpha for hist graph
#       bins:               bins for hist graph
#       titles:             titles of transitions
def plot_hist(matrix1_array, matrix2_array, title="Log-Odds Score Comparison",
              label1="1st sequence", label2="2nd sequence",
              labelx="log2-bits", labely="Frequency",
              alpha=0.7, bins=50):

    print_log('debug', ">>> Starting function: plot_hist")

    # Initialize
    color1 = "dimgray"
    color2 = "red"
    plt.xlabel(labelx)
    plt.ylabel(labely)
    print_log('debug', ">>> Initializing histogram with:",
              "\nLabel X:", labelx,
              "\nLabel Y:", labely,
              "\nLabel 1:", label1,
              "\nLabel 2:", label2)

    # Create graphs
    plt.hist(matrix1_array, bins=bins, color=color1, label=label1, alpha=alpha)
    plt.hist(matrix2_array, bins=bins, color=color2 ,label=label2, alpha=alpha)

    # Plot
    plt.title(title)
    plt.legend()
    plt.show()

# %% {"jupyter": {"source_hidden": true}}
# Matrix Norm Function
#   Args:
#       A: Matrix
#   Returns norm of matrix A
def calc_norm(A):
    print_log('debug', ">>> Starting function: calc_norm")
    print_log('debug', ">>> Matrix input:\n", A)

    # Get conjugate of A
    A_conjugate = np.conjugate(A)
    print_log('debug', ">>> Matrix input, conjugate:\n", A_conjugate)

    # Get transpose of A conjugate
    A_dagger = np.transpose(A_conjugate)
    print_log('debug', ">>> Matrix input, transpose conjugate:\n", A_dagger)

    # Product of A_dagger and A
    P = np.dot(A_dagger, A)
    print_log('debug', ">>> Matrix input dagger @ matrix input = P:\n", P)

    # Get eigenvalues of P
    eigenvalues = np.linalg.eigvals(P)
    print_log('debug', ">>> Eigenvalues of matrix P:\n", eigenvalues)

    # Get max eigenvalue
    max_eigenvalue = np.max(eigenvalues)
    print_log('debug', ">>> Max eigenvalue of matrix P:\n", max_eigenvalue)

    # Get square root of max eigenvalue aka norm of matrix input
    norm_A = np.sqrt(max_eigenvalue)

    # Check if norm is higher than 1
    if norm_A > 1:
        print_log('warn',
        "Norm of matrix input is higher than 1, so the resulting unitary matrix U contains C = A/norm(A) in its top left corner (not A)")

    return norm_A

# %% {"jupyter": {"source_hidden": true}}
# Unitary Matrix Function
#   Calculates a unitary matrix that contains a NON unitary matrix A
#   in its top left corner
#   Args:
#       A: Non unitary matrix
#   Returns unitary matrix U
def calc_unitary(A, norm_A):
    print_log('debug', ">>> Starting function: calc_unitary")
    print_log('debug', ">>> Matrix input:\n", A)
    print_log('debug', ">>> Norm of matrix input:\n", norm_A)

    # Calculate norm of input matrix A
    # norm_A = calc_norm(A)
    # print_log('debug', ">>> Norm of matrix input:\n", norm_A)

    # Get number of rows/columns of A (I guess they are equal)
    n = A.shape[0]
    print_log('debug', ">>> Number of rows/columns of matrix input:\n", n)

    # Check if norm is lower or equal to 1
    if norm_A <= 1:
        # Top left corner will contain A
        top_left = A
    # Check if norm is greater than 1
    else:
        # Top left corner will contain C, which is A/norm_A
        top_left = A/norm_A

    # Calculate X_dagger@X and X@X_dagger (needed later on)
    # Where X is top left corner
    top_left_dagger = np.transpose(np.conjugate(top_left))
    top_left_x_top_left_dagger = np.dot(top_left, top_left_dagger)
    top_left_dagger_x_top_left = np.dot(top_left_dagger, top_left)
    print_log('debug', ">>> Matrix top left:\n", top_left)

    # Bottom left
    bottom_left = sqrtm(np.identity(n) - top_left_dagger_x_top_left)
    print_log('debug', ">>> Matrix left right:\n", bottom_left)

    # Top right
    top_right = sqrtm(np.identity(n) - top_left_x_top_left_dagger)
    print_log('debug', ">>> Matrix top right:\n", top_right)

    # Bottom right
    bottom_right = -top_left_dagger
    print_log('debug', ">>> Matrix bottom right:\n", bottom_right)

    # Unitary matrix U
    U = np.block([
        [top_left, top_right],
        [bottom_left, bottom_right]
        ])

    # It seems that U could have imaginary parts for some reason...
    # Remove them but WARN the user
    if np.any(np.iscomplex(U)):
        print_log('debug', "Unitary matrix U contains imaginary parts:\n", U)
        print_log('warn', "Unitary matrix U contains imaginary parts, removing them...")
        U = np.real(U)

    return U

# %% {"jupyter": {"source_hidden": true}}
# Validate Top Left Matrix Corner
#   Args:
#       A:      initial matrix
#       norm:   norm of A
#       U:      unitary generated matrix
#   Returns True or False based on if top left corner of U is equal to
#   top left corner of A or A/norm(A) based on value of norm.
def validate_top_left(A, norm, U):
    is_valid = False

    print_log('debug', ">>> Starting function: validate_top_left")
    print_log('debug', ">>> Initial matrix input:\n", A)
    print_log('debug', ">>> Norm of matrix input:\n", norm)
    print_log('debug', ">>> Unitary matrix U:\n", U)

    # Get number of column or row size of initial matrix A,
    # to determine the size of the top left corner of U.
    n = A.shape[0]
    print_log('debug', ">>> Number of rows/columns of matrix input:\n", n)

    # Calculate top left corner based on norm
    if norm <= 1:
        top_left_U_wannabe = A
    else:
        top_left_U_wannabe = A/norm
    print_log('debug', ">>> Matrix top left corner based on norm:\n", top_left_U_wannabe)

    # Get top left corner of U
    top_left_U = U[0:n, 0:n]
    print_log('debug', ">>> Matrix top left corner of U:\n", top_left_U)

    # Compare
    if np.allclose(top_left_U_wannabe, top_left_U):
        is_valid = True

    return is_valid

# %% {"jupyter": {"source_hidden": true}}
# Validate Unitary Function
#   Args:
#       U: Unitary matrix
#   Returns True or False based on if U is unitary
def validate_unitary(U):
    is_unitary = False

    print_log('debug', ">>> Starting function: validate_unitary")
    print_log('debug', ">>> Matrix input:\n", U)

    # Get number of rows/columns of U (I guess they are equal)
    n = U.shape[0]
    print_log('debug', ">>> Number of rows/columns of matrix input:\n", n)

    # Check if U is unitary by computing U@U_dagger
    U_dagger = np.transpose(np.conjugate(U))
    U_dagger_x_U = np.dot(U_dagger, U)
    print_log('debug', ">>> Matrix input dagger @ matrix input:\n", U_dagger_x_U)

    # Check if U_dagger_x_U is identity matrix
    if np.allclose(U_dagger_x_U, np.identity(n)):
        print_log('debug', ">>> U is unitary")
        is_unitary = True

    return is_unitary

# %% {"jupyter": {"source_hidden": true}}
# IBM Connect Function
#   Makes initial connection to IBM Cloud Server for Qiskit
#   Returns service of the connection
def connect_ibm():
    print_log('debug', ">>> Starting function: connect_ibm")

    # Verify Qiskit availability
    if not qiskit.__version__:
        print_log('error', "Qiskit not set properly")
    print_log('debug', ">>> Qiskit Version: ", qiskit.__version__)

    # Verify IBM Qiskit token/instance existence
    if not IBM_TOKEN:
        print_log('error', "Environment variable IBMQ_TOKEN not set, create it...")

    if not IBM_INSTANCE:
        print_log('error', "Environment variable IBMQ_INSTANCE not set, create it...")

    # Save account
    QiskitRuntimeService.save_account(
        name=IBM_NAME,
        channel=IBM_CHANNEL,
        instance=IBM_INSTANCE,
        token=IBM_TOKEN,
        overwrite=True, set_as_default=True)

    # Load account
    service = QiskitRuntimeService(name=IBM_NAME)

    # Verify account connection
    account=service.active_account()
    print_log('info', "Channel connected to IBM Cloud:", account.get("channel"))
    print_log('debug', ">>> Instance connected to IBM Cloud:", account.get("instance"))
    print_log('debug', ">>> List of available backends:", service.backends())

    return service

# %% {"jupyter": {"source_hidden": true}}
# Create Unitary Circuit Function
#   Args:
#       U: Unitary matrix
#   Returns QuantumCircuit, created by a unitary matrix
def create_unitary_circuit(U):
    print_log('debug', ">>> Starting function: create_unitary_circuit")

    # Create unitary circuit gates
    gates = UnitaryGate(U)
    print_log('debug', ">>> Unitary circuit gates:\n", gates)

    # Get number of quantum/classical bits (classical probably always zero)
    qbits = gates.num_qubits
    cbits = gates.num_clbits
    print_log('debug', ">>> Number of quantum bits:", qbits)
    print_log('debug', ">>> Number of classical bits:", cbits)

    # Create circuit
    circuit = QuantumCircuit(qbits, cbits)

    # Add gates

    # 1. append() adds circuit as a single entity
    # circuit.append(gates,
    #                [q for q in range(0,qbits)],
    #                [c for c in range(0,cbits)])

    # 2. unitary() apply gates to qubits (...)
    circuit.unitary(gates, [q for q in range(0,qbits)])

    # 3. compose() combine instructions of 2 circuits
    # circuit.compose(gates, qubits=[q for q in range(0,qbits)], inplace=True)

    return circuit

# %% {"jupyter": {"source_hidden": true}}
# Print Decomposed Circuit Function
#   Args:
#       circuit: QuantumCircuit
#   Returns decomposed circuit
def get_decomposed_circuit(circuit):
    print_log('debug', ">>> Starting function: print_decomposed_circuit")

    # Print decomposed circuit
    decomposed_circuit = circuit.decompose()

    return decomposed_circuit

# %% {"jupyter": {"source_hidden": true}}
# Calculate the betas based on two matrices.
# Use 2 as a base of log.
#   Args:
#       matrix1:    1st input of probabilities
#       matrix2:    2nd input of probabilities
#   Returns the beta matrix of every possible transition
def calc_betas(matrix1, matrix2):
    print_log('debug', ">>> Starting function: calc_betas")

    # Epsilon smoothing for impossible probabilities(P=0)
    epsilon = 1e-9

    # Number of states
    num_states = len(matrix1)

    # Calculate:
    betas = [[ (np.log2((matrix1[i][j] + epsilon)/matrix2[i][j]))
              for j in range(0, num_states)]
             for i in range(0, num_states)]
    print_log('debug', ">>> betas matrix:\n", betas)

    return betas

# %% {"jupyter": {"source_hidden": true}}
# *** AI generated *** QSVT
# NEEDS FIXING: My matrices are ROW normalized (each row sum = 1) and NOT COL!
# def qsvt_step_transition(matrix, current, steps=1):
#     print_log('debug', ">>> Starting function: qsvt_step_transition")
#
#     print_log('debug', ">>> Matrix input:\n", matrix)
#     print_log('debug', ">>> Current step probabilities: ", current)
#     print_log('debug', ">>> Steps to run: ", steps)
#
#     # Input check
#     if (len(current) != len(matrix[0])):
#         print_log('error', 'Current Step Probability matrix does not have column dim equal to Transition Matrix row dim')
#     if (steps <= 0):
#         print_log('error', 'Number of transition steps cannot be less or equal to 0')
def qsvt_step_transition(T, prob_vector, steps=1):
    """
    Equivalent to step_transition using QSVT.

    Parameters:
    - T: 2D numpy array, classical stochastic transition matrix (columns sum to 1).
    - prob_vector: 1D numpy array, initial probability distribution (sums to 1).
    - steps: int (t), number of transition steps to compute (P(x) = x^t).

    Returns:
    - new_prob_vector: 1D numpy array, state probabilities after `steps` transitions.
    """
    prob_vector = np.array(prob_vector, dtype=float)
    dim_system = len(prob_vector)
    n_sys_wires = int(np.ceil(np.log2(dim_system)))

    # Pad probability vector to power of 2 if needed
    if len(prob_vector) < 2**n_sys_wires:
        padded_prob = np.zeros(2**n_sys_wires)
        padded_prob[:dim_system] = prob_vector
        prob_vector = padded_prob

    # 1. Map probabilities to quantum probability amplitudes: |psi_0> = sum(sqrt(p_i) |i>)
    initial_amplitudes = np.sqrt(prob_vector)
    initial_amplitudes /= np.linalg.norm(initial_amplitudes)

    # 2. Operator normalization: C = T / s such that ||C||_2 <= 1
    # For a square block-encoding embedding in PennyLane, 1 ancilla qubit is added
    s = np.linalg.norm(T, 2)
    C = T / s if s > 1.0 else T
    norm_factor = s if s > 1.0 else 1.0

    # 3. Setup Wires: Wire 0 is Ancilla, Wire 1..n are System
    n_total_wires = n_sys_wires + 1
    ancilla_wire = 0
    sys_wires = list(range(1, n_total_wires))
    all_wires = [ancilla_wire] + sys_wires

    # 4. Define target polynomial P(x) = x^t
    # In ascending coefficient order: [c_0, c_1, ..., c_steps]
    target_poly = [0.0] * steps + [1.0]

    dev = qml.device("default.qubit", wires=all_wires)

    @qml.qnode(dev)
    def circuit():
        # Prepare initial state in system register
        qml.StatePrep(initial_amplitudes, wires=sys_wires)

        # Apply QSVT: encodes C and applies P(C) = C^steps
        qml.qsvt(
            C,
            target_poly,
            encoding_wires=all_wires,
            block_encoding="embedding"
        )
        return qml.state()

    # Execute circuit
    raw_state = circuit()

    # 5. Extract state where ancilla is |0>
    # In PennyLane wire order [ancilla, sys...], ancilla=0 corresponds to the first half of indices
    half_dim = 2**n_sys_wires
    projected_amplitudes = raw_state[:half_dim][:dim_system]

    # Account for normalization factor (C^t = (T/s)^t -> T^t = s^t * C^t)
    unnormalized_probs = np.abs(projected_amplitudes)**2 * (norm_factor**(2 * steps))

    # Normalize to form a valid classical probability distribution
    new_prob_vector = unnormalized_probs / np.sum(unnormalized_probs)
    return new_prob_vector


# %% {"jupyter": {"source_hidden": true}}
# Find T-step transition probability matrix
#   Args:
#       matrix:     probabilities transition NxN matrix
#       current:    current step probability 1xN matrix
#       steps:      #t steps to transition (default=1)
#   Returns the t-step transition probability matrix
def step_transition(matrix, current, steps=1):
    print_log('debug', ">>> Starting function: step_transition")

    print_log('debug', ">>> Matrix input:\n", matrix)
    print_log('debug', ">>> Current step probabilities: ", current)
    print_log('debug', ">>> Steps to run: ", steps)

    # Input check
    if (len(current) != len(matrix[0])):
        print_log('error', 'Current Step Probability matrix does not have column dim equal to Transition Matrix row dim')
    if (steps <= 0):
        print_log('error', 'Number of transition steps cannot be less or equal to 0')

    # Taking one step in the Markov chain corresponds to multiplying by P on the right.
    # matrix raised in steps:
    raised_matrix = np.linalg.matrix_power(matrix, steps)
    print_log('debug','>>> Raised matrix in power of:', steps, '\n', raised_matrix)

    # Create target transition step probability matrix
    t_trans = np.dot(current, raised_matrix)
    print_log('debug', ">>> Target transition step probability matrix: ", t_trans)

    return t_trans

# %% {"jupyter": {"source_hidden": true}}
# Find next step in Markov Chain using t-step transition with t=1
#   Args:
#       matrix:     transition matrix
#       current:    current step ID
#       titles:     title of transitions (optional)
#   Returns the next step ID
def get_next_step_classical(matrix, current, titles=None):
    print_log('debug', ">>> Starting function: get_next_step_classical")

    print_log('debug', ">>> Matrix input:\n", matrix)
    print_log('debug', ">>> Current step ID: ", current)

    # Number of states
    num_states = len(matrix)

    # Create current step probability matrix
    current_step_matrix = np.block([0]*num_states)
    current_step_matrix[current] = 1

    # Random next step based on probs
    next_step_id = np.random.choice(
            [x for x in range(0, len(matrix[current]))],
            p=step_transition(matrix, current_step_matrix))

    print_log('debug', ">>> Next step ID: ", next_step_id)

    # Print info log if titles are given
    if titles:
        print_log('debug', ">>> Step: ", titles[current], " -> ", titles[next_step_id])

    return next_step_id


# %% {"jupyter": {"source_hidden": true}}
# Calculate log-odds score of a sequence of X steps
#   Args:
#       init_step:      initial step
#       matrix:         transition matrix
#       betas:          betas matrix
#       titles          title of transitions
#       steps:          X number of steps of the sequence
#   Returns the log-odds score S of the sequence
def simulate_sequence_classical(init_step, matrix, betas, titles, steps=1000):
    print_log('debug', ">>> Starting function: simulate_sequence_classical")

    # Initialize Sequence (betas) summary
    S = 0
    S_string = "|| "

    # Add init step
    current_step = init_step
    S_string += titles[current_step]

    # Iterate steps
    for i in range(0, steps):
        # Calculate next step
        next_step = get_next_step_classical(matrix, current_step, titles)

        # Calculate sequence string and betas summary
        S_string += " -> " + titles[next_step]
        S += betas[current_step][next_step]

        # Debug log
        print_log('debug', ">>> It=", i, "> Beta for:", titles[current_step], "--", titles[next_step],
                  " = ", betas[current_step][next_step])

        # Prepare step for next iteration
        current_step = next_step

    # Close sequence string
    S_string += " ||"

    return S, S_string

# %% {"jupyter": {"source_hidden": true}}
# Compare log-odds scores
# If matrix2 input is omitted, background noise will be used
# If init step is omitted, random value will be used
# If times/steps inputs are omitted, 100 will be used for both
#   Args:
#       titles:         titles of transitions
#       matrix1:        transition matrix 1 input
#       matrix2:        transition matrix 2 input
#       init_step:      initial step for both sequences
#       times:          # times sequences will be simulated
#       steps:          # steps each sequence will run
#   Returns the sequence matrix for each matrix input
def compare_sequence_classical(titles, matrix1, matrix2=None, init_step=None, times=100, steps=100):
    print_log('debug', ">>> Starting function: compare_sequence_classical")

    # Number of all possible states
    num_states = len(titles)
    states_id_array = [i for i in range(0, num_states)]
    print_log('debug', ">>> Num of states based on titles input: ", num_states,
                       " and states id array\n:", states_id_array)

    # Example of background noise:
    # BG noise is 0.25 for every transition when there are 4 possible states
    if matrix2 is None:
        matrix2 = np.block([[ 1/num_states for i in states_id_array] for i in states_id_array])
        print_log('debug', ">>> Background noise matrix2:\n", matrix2)

    # Calculate betas
    betas = calc_betas(matrix1, matrix2)
    print_log('debug', ">>> Betas:\n", betas)

    # Initialize
    target_array, bg_array = [], []                                             # Target/Background sequences arrays
    if init_step is None: init_step = np.random.choice(states_id_array)         # Random init step if None
    print_log('debug', ">>> Init step = ", init_step, "--", titles[init_step])

    # Calculate M1/M2 sequences
    # String sequences of each run are unused for now
    for it in range(0, times):
        # Sequence Target
        target_seq, target_seq_string = simulate_sequence_classical(init_step, matrix1, betas, titles, steps=steps)
        target_array.append(target_seq)

        # Sequence Background
        bg_seq, bg_seq_string = simulate_sequence_classical(init_step, matrix2, betas, titles, steps=steps)
        bg_array.append(bg_seq)

    return target_array, bg_array

# %% [markdown]
# ## <a id="quantum-markov-chains-title-anchor"> Quantum Markov Chain
# [Add something here]

# %% [markdown]
# ### <a id="quantum-transblocks-subtitle-anchor"> Quantum Transitions
# [Add something here]... Since the transition matrix is not unitary in some (most?) cases, we must
# compute the unitary matrix using the operator norm.

# %% [markdown]
# ### <a id="compute-unitary-matrix-subtitle-anchor"> Compute Unitary Matrix
# The operator norm, or spectral norm is the largest singular value of A.
#
# Singular values are the square roots of the eigenvalues of $A^{\dagger}A$
#
# Steps:
# - Compute $P=A^{\dagger}A$
# - Compute the eigenvalues of $P$.
# - Find the maximum eigenvalue.
# - Compute the square root of the maximum eigenvalue.
#
# Or oneliner:
# $||A||_{2} = \sqrt{\lambda_{\max}(A^{\dagger}A)}$
#
# This equals to the norm of A, which:
# - If less than 1: top left corner of the matrix is $C=A/||A||_{2}$
# - If greater than 1: top left corner of the matrix is $A$
#
# So TopLeft equals A or C.
# And the rest of the Unitary matrix U, equals to:
# $$ U =
# \begin{pmatrix}
# TopLeft & \sqrt{I - TopLeft^{\dagger} TopLeft} \\\\
# \sqrt{I - TopLeft TopLeft^{\dagger}} & - TopLeft^{\dagger}
# \end{pmatrix}
# $$
#
#

# %% [markdown]
# ## <a id="examples-title-anchor"> Examples

# %% [markdown]
# ### <a id="classical-gaussianwaves-example-subtitle-anchor"> Classical GaussianWaves Example
# Taken from a probabilistic model
# <sup>[[3]](#markov-chain-simplified-ref-anchor)</sup>
#  ,this is the transition matrix that showcases the changes of states with their probabilities
# <table>
#   <tr><th>States</th><th>Accelerate</th><th>Constant Speed</th><th>Idling</th><th>Brake</th></tr>
#   <tr><th>Accelerate</th><td>$0.3$</td><td>$0.2$</td><td>$0$</td><td>$0.5$</td></tr>
#   <tr><th>Constant Speed</th><td>$0.1$</td><td>$0.4$</td><td>$0$</td><td>$0.5$</td></tr>
#   <tr><th>Idling</th><td>$0.8$</td><td>$0$</td><td>$0.2$</td><td>$0$</td></tr>
#   <tr><th>Brake</th><td>$0.4$</td><td>$0.05$</td><td>$0.5$</td><td>$0.05$</td></tr>
# </table>

# %%
# Matrix
gaussianwaves_matrix = np.block([[0.3, 0.2, 0, 0.5],
                                 [0.1, 0.4, 0, 0.5],
                                 [0.8, 0, 0.2, 0],
                                 [0.4, 0.05, 0.5, 0.05]])
print_log('info', 'classical gaussianwaves matrix =\n', gaussianwaves_matrix)

# %%
# Graph
gaussianwaves_nodes=['Accelerate', 'Constant Speed', 'Idling', 'Brake']
gaussianwaves_edges=[('Accelerate', 'Accelerate', 0.3), ('Accelerate', 'Constant Speed', 0.2), ('Accelerate', 'Brake', 0.5),
       ('Constant Speed', 'Accelerate', 0.1), ('Constant Speed', 'Constant Speed', 0.4), ('Constant Speed', 'Brake', 0.5),
       ('Idling', 'Accelerate', 0.8), ('Idling', 'Idling', 0.2),
       ('Brake', 'Accelerate', 0.4), ('Brake', 'Constant Speed', 0.05), ('Brake', 'Idling', 0.5), ('Brake', 'Brake', 0.05)]
plot_graph(gaussianwaves_nodes, gaussianwaves_edges, 'GaussianWaves Transition Graph')

# %%
# Show different examples of transitions
# 1 step, starting at idling:
gw_init_state_prob = np.block([0,0,1,0])
gw_1step_prob = step_transition(gaussianwaves_matrix, gw_init_state_prob, steps=1)
print_log("info", "1 step probabilities with init state: Idling->\n", gw_1step_prob)

# 2 step, starting at idling:
gw_init_state_prob = np.block([0,0,1,0])
gw_2step_prob = step_transition(gaussianwaves_matrix, gw_init_state_prob, steps=2)
print_log("info", "2 step probabilities with init state: Idling->\n", gw_2step_prob)


# %%
# Validate Markov Model against background noise and plot
gaussianwaves_seq_target, gaussianwaves_seq_bg = compare_sequence_classical(
        titles=gaussianwaves_nodes,
        matrix1=gaussianwaves_matrix)
plot_hist(matrix1_array=gaussianwaves_seq_target,
          matrix2_array=gaussianwaves_seq_bg,
          title="Gaussian Waves Example Log-Odds Score Comparison",
          label1="Markov Model Sequences",
          label2="Background Noise Sequences")

# %% [markdown]
# <a href="#quantum-gaussianwaves-example-subtitle-anchor">[▼ Jump to Quantum GaussianWaves Example ▼]</a>

# %% [markdown]
# ### <a id="quantum-gaussianwaves-example-subtitle-anchor"> Quantum GaussianWaves Example
# Classical transition matrix created in the [▲ Classical GaussianWaves Example ▲](#classical-gaussianwaves-example-subtitle-anchor).

# %%
# Initial Gaussian Waves Matrix
print_log('info', "GaussianWaves Matrix:\n", gaussianwaves_matrix)
print_log('info', "Is GaussianWaves Matrix unitary?:\n", validate_unitary(gaussianwaves_matrix))

# %%
# Norm
gaussian_waves_norm = calc_norm(gaussianwaves_matrix)
print_log('info', "Norm of GaussianWaves Matrix:\n", gaussian_waves_norm)

# Make unitary
gaussian_waves_unitary = calc_unitary(gaussianwaves_matrix, gaussian_waves_norm)
print_log('info', "Unitary matrix that contains GaussianWaves Matrix in top left corner:\n", gaussian_waves_unitary)
print_log('info', "Is matrix unitary ?:\n", validate_unitary(gaussian_waves_unitary))

# Confirm top left corner
print_log('info', "Is top left corner of Unitary matrix equal to initial matrix, based on norm?:\n",
          validate_top_left(gaussianwaves_matrix, gaussian_waves_norm, gaussian_waves_unitary))

# %%
# Quantum circuit of GaussianWaves Matrix
gaussian_waves_circuit = create_unitary_circuit(gaussian_waves_unitary)
print_log('info', "Quantum circuit of GaussianWaves Matrix:\n", get_decomposed_circuit(gaussian_waves_circuit))

# %% [markdown]
# ## <a id="more-examples-title-anchor"> More Examples

# %% [markdown]
# ### <a id="classical-coin-flip-example-subtitle-anchor"> Coin Flip Example
# Here is a simple example of a coin flip Markov Chain
# <sup>
#  [[5]](#coin-flip-example-ref-anchor)
# </sup>
# where the coin can only have two states: heads (H) or tails (T). At each step, we flip the (fair, balanced) coin and produce the new state which is **H or T** with equal probability. The probability of each transition should be **$\frac{1}{2}$** and the transition matrix should look like:
# $$P(H|H) = P(H|T) = P(T|H) = P(T|T) = \frac{1}{2}$$
# <table>
#   <tr><th>States</th><th>H</th><th>T</th></tr>
#   <tr><th>H</th><td>$\frac{1}{2}$</td><td>$\frac{1}{2}$</td></tr>
#   <tr><th>T</th><td>$\frac{1}{2}$</td><td>$\frac{1}{2}$</td></tr>
# </table>

# %%
# Matrix
coin_flip_matrix = np.array([[0.5, 0.5], [0.5, 0.5]])
print_log('info', 'classical coin flip matrix =\n', coin_flip_matrix)

# %%
# Graph
nodes=['H', 'T']
edges=[('H', 'H', 0.5), ('H', 'T', 0.5),
       ('T', 'H', 0.5), ('T', 'T', 0.5)]
plot_graph(nodes, edges, 'Coin Flip Transition Graph')

# %% [markdown]
# <a href="#quantum-coin-flip-example-subtitle-anchor">[▼ Jump to Quantum Coin Flip Example ▼]</a>

# %% [markdown]
# ### <a id="quantum-coin-flip-example-subtitle-anchor"> Quantum Coin Flip Example
# [Add coin flip example here]...

# %% [markdown]
# ### <a id="classical-code-example-subtitle-anchor"> Classical Code Example
# Slides example of some transitions that consists of 4 states. The transition matrix should look like:
# $$P(A|B) = P(A|C) = P(D|B) = P(D|C) = \frac{1}{2}$$
# $$P(B|A) = P(B|B) = P(B|C) = P(B|D) = P(C|A) = P(C|B) = 0$$
# $$P(B|C) = P(C|A) = 1$$
# <table>
#   <tr><th>States</th><th>A</th><th>B</th><th>C</th><th>D</th></tr>
#   <tr><th>A</th><td>$0$</td><td>$\frac{1}{2}$</td><td>$\frac{1}{2}$</td><td>$0$</td></tr>
#   <tr><th>B</th><td>$0$</td><td>$0$</td><td>$1$</td><td>$0$</td></tr>
#   <tr><th>C</th><td>$1$</td><td>$0$</td><td>$0$</td><td>$0$</td></tr>
#   <tr><th>D</th><td>$\frac{1}{2}$</td><td>$\frac{1}{2}$</td><td>$0$</td><td>$0$</td></tr>
# </table>

# %%
# Matrix
code_matrix = np.array([[0, 0.5, 0.5, 0],
                        [0, 0, 1, 0],
                        [1, 0, 0, 0],
                        [0.5, 0.5, 0, 0]])
print_log('info', 'classical code matrix =\n', code_matrix)

# %%
# Graph
nodes=['A', 'B', 'C', 'D']
edges=[('A', 'B', 0.5), ('A', 'C', 0.5),
       ('B', 'C', 1),
       ('C', 'D', 1),
       ('D', 'A', 0.5), ('D', 'B', 0.5)]
plot_graph(nodes, edges, 'Code Transition Graph')

# %% [markdown]
# <a href="#quantum-code-example-subtitle-anchor">[▼ Jump to Quantum Code Example ▼]</a>

# %% [markdown]
# ### <a id="quantum-code-example-subtitle-anchor"> Quantum Code Example
# Extract the matrix out of the possible transitions presented in the graph of the classical code example
# in the [▲ Classical Code Example ▲](#classical-code-example-subtitle-anchor).
#
# Node matching 'A': |00⟩, 'B': |01⟩, 'C': |10⟩, 'D': |11⟩
#
# Node |00⟩ has two equally possible options: |01⟩ and |10⟩, so transitions equal:
#
# $|00⟩ \rightarrow \frac{1}{\sqrt{2}}(|01⟩ + |10⟩)$
#
# Similarly for all the other nodes:
#
# $|01⟩ \rightarrow |11⟩$
#
# $|10⟩ \rightarrow |00⟩$
#
# $|11⟩ \rightarrow \frac{1}{\sqrt{2}}(|00⟩ - |01⟩)$
#
# So the next superposition state is:
# $$|q_{t+1}⟩ = \frac{\sqrt{2}-1}{\sqrt{2}}|00⟩ + \frac{2}{\sqrt{2}}|01⟩ + \frac{1}{\sqrt{2}}|10⟩ + |11⟩$$
#
# And for starting state:
# $$|q_{t}⟩ = \frac{1}{2}(|00⟩ + |01⟩ + |10⟩ + |11⟩)$$
#
# The matrix should look like this:
# $$B =
# \begin{pmatrix}
# \frac{2(\sqrt{2}-1)}{\sqrt{2}} & 0 & 0 & 0 \\\\
# 0 & \frac{4}{\sqrt{2}} & 0 & 0 \\\\
# 0 & 0 & 2\sqrt{2} & 0 \\\\
# 0 & 0 & 0 & 2 \\\\
# \end{pmatrix}$$
#
# Because $|q_{t+1}⟩ = B|q_{t}⟩$ and
# $$|q_{t}⟩ =
# \begin{pmatrix}
# \frac{1}{2} \\\\
# \frac{1}{2} \\\\
# \frac{1}{2} \\\\
# \frac{1}{2} \\\\
# \end{pmatrix}$$
#
#
# $$ A =
# \begin{pmatrix}
# 2-\sqrt{2} & 0 & 0 & 0 \\\\
# 0 & 2\sqrt{2} & 0 & 0 \\\\
# 0 & 0 & \sqrt{2} & 0 \\\\
# 0 & 0 & 0 & 2
# \end{pmatrix}
# $$

# %%
# Initial Classical matrix
print_log('info', "Matrix:\n", code_matrix)


# %%
# Calculate norm of A for a non unitary matrix
code_norm = calc_norm(code_matrix)
print_log('info', "Norm of matrix:\n", code_norm)

# Calculate unitary matrix for a non unitary matrix
code_unitary = calc_unitary(code_matrix, code_norm)
print_log('info', "Unitary matrix, calculated from not-unitary initial matrix:\n", code_unitary)

# Validate Unitary
print_log('info', "Is matrix unitary?\n", validate_unitary(code_unitary))

# Validate top left corner
print_log('info', "Is top left corner of Unitary equal to initial matrix, based on its norm?\n",
          validate_top_left(code_matrix, code_norm, code_unitary))

# %%
# Create Quantum Circuit
code_circuit = create_unitary_circuit(code_unitary)
print_log('info', "Quantum Circuit:\n", get_decomposed_circuit(code_circuit))

# %% [markdown]
# ### <a id="quantum-pennylane-example-subtitle-anchor"> Quantum Pennylane Example
#
# Non Unitary Matrix example (COL normalized)
# <sup>[[6]](#pennylane-example-ref-anchor)</sup>
#
# $$ B =
# \begin{pmatrix}
# 0.6 & 0.2 \\\\
# 0.4 & 0.8
# \end{pmatrix}
# $$

# %%
# Oneliners example for Pennylane example:
pennylane_matrix=np.array([[0.6, 0.2], [0.4, 0.8]])
print_log('info', "Matrix:\n", pennylane_matrix)
pennylane_norm = calc_norm(pennylane_matrix)
pennylane_unitary = calc_unitary(pennylane_matrix, pennylane_norm)
print_log('info', "Unitary that contains initial matrix in top left corner:\n", pennylane_unitary)
print_log('info', "Is matrix unitary ?:\n", validate_unitary(pennylane_unitary))
print_log('info', "Is top left corner of Unitary equal to initial matrix, based on norm?:\n",
          validate_top_left(pennylane_matrix, pennylane_norm, pennylane_unitary))

# %%
# Quantum circuit of Pennylane example:
pennylane_circuit = create_unitary_circuit(pennylane_unitary)
print_log('info', "Quantum PennyLane Circuit:\n", get_decomposed_circuit(pennylane_circuit))

# %%
# QSVT examples
T = np.array([
     [0.6, 0.2],
     [0.4, 0.8]
])

# Initial probability matrix / vector: state |0> with probability 1
S0 = np.array([1.0, 0.0])

# Run 2 transition steps
steps = 1
S_qsvt = qsvt_step_transition(pennylane_matrix, S0, steps=steps)

# Classical validation: S_2 = T^2 * S_0
S_classical = np.linalg.matrix_power(pennylane_matrix, steps) @ S0
# S_classical = step_transition(T, S0, steps=steps)

print(f"QSVT Result after {steps} steps:     ", np.round(S_qsvt, 4))
print(f"Classical Result after {steps} steps:", np.round(S_classical, 4))

# %% [markdown]
# ## <a id="appendix-title-anchor"> Appendix

# %% [markdown]
# ## <a id="references-title-anchor"> References
# - <a id="stochastic-model-ref-anchor"></a>[1]
#   <a href="https://en.wikipedia.org/wiki/Stochastic_process">
#   Stochastic Model
# - <a id="markov-chain-ref-anchor"></a>[2]
#   <a href="https://en.wikipedia.org/wiki/Markov_chain">
#   Markov Chain
# - <a id="markov-chain-simplified-ref-anchor"></a>[3]
#   <a href="https://www.gaussianwaves.com/2020/03/markov-chains-simplified/">
#   Markov chains simplified
# - <a id="bayes-rule-ref-anchor"></a>[4]
#   <a href="https://en.wikipedia.org/wiki/Bayes%27_theorem">
#   Bayes' Theorem
# - <a id="coin-flip-example-ref-anchor"></a>[5]
#   <a href="https://phys.libretexts.org/Bookshelves/Mathematical_Physics_and_Pedagogy/Computational_Physics_(Chong)/12%3A_Markov_Chains/12.01%3A_The_Simplest_Markov_Chain-_The_Coin-Flipping_Game">
#   Coin Flipping Game
# - <a id="pennylane-example-ref-anchor"></a>[6]
#   <a href="https://pennylane.ai/qml/demos/tutorial_intro_qsvt">
#   Pennylane Example
# - <a id="basics-ref-anchor"></a>[7] GeekForGeeks
#   - <a href="https://www.geeksforgeeks.org/maths/probability-theory/">
#   Probability Theory
#   - <a href="https://www.geeksforgeeks.org/maths/conditional-probability/">
#   Conditional Probability
#   - <a href="https://www.geeksforgeeks.org/maths/probability-distribution/">
#   Probability Distributions
# - <a id="total-prob-anchor"></a>[8]
#   <a href="https://byjus.com/maths/total-probability-theorem/">
#   Total Probability Theorem
# - <a id="chain-prob-anchor"></a>[9]
#   <a href="https://medium.com/@fr4nk/understanding-the-chain-rule-of-probability-for-language-models-c31864d24ad5">
#   Chain Rule of Probability
# - <a id="chapman-kolmogorov-anchor"></a>[10]
#   <a href="https://probabilitytopics.wordpress.com/2017/09/09/chapman-kolmogorov-equations/">
#   Chapman-Kolmogorov Equation
# - <a id="odds-anchor"></a>[11]
#   <a href="https://www.statisticshowto.com/log-odds/">
#   Log Odds
# - <a id="llr-anchor"></a>[12]
#   <a href="https://medium.com/data-science/the-likelihood-ratio-test-463455b34de9">
#   Log Likelihood Ratio (Test)
# - <a id="qc-anchor"></a>[13]
#   Andy Matuschak and Michael A. Nielsen, “How Quantum Teleportation Works”, https://quantum.country/teleportation, San Francisco (2019).

# %% [markdown]
# <a href="#header-title-anchor">[▲ Back to Top ▲]</a>
