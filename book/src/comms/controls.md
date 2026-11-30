# Control: state-space models, PID controllers and the Kalman filter

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Describe a linear dynamic system and test its stability, controllability and observability; drive a plant's output to a setpoint by feedback; estimate a hidden state from noisy measurements |
| **Devised by** | Rudolf Kálmán (1960), state-space controllability and observability and the Kalman filter; Nicolas Minorsky (1922), PID control; John Ziegler and Nathaniel Nichols (1942), PID tuning |
| **Accuracy** | The Kalman filter is the minimum-variance linear estimator when its model is right; on a tracking test it halves the measurement error (below) |
| **Cost** | $O(n^2)$ per step for a state-space model with $n$ states; $O(1)$ for PID; $O(n^3 + m^3)$ per step for a Kalman filter with $m$ measurements |
| **Read first** | [Background: frequency responses](../filters/index.md#background-frequency-responses-and-transfer-functions), [Preliminaries: probability](../preliminaries.md#probability-in-brief) |
| **API** | [`StateSpace`](../../api/lib_jsl_dsp/discrete/controls/state_space/struct.StateSpace.html) (`new_standard`, `new`, `step`, `to_standard`, `get_poles`, `is_stable`, `is_controllable`, `is_observable`), [`PidController`](../../api/lib_jsl_dsp/discrete/controls/pid/struct.PidController.html), [`KalmanFilter`](../../api/lib_jsl_dsp/discrete/controls/kalman/struct.KalmanFilter.html) |

</div>

## Overview

A **state-space model** describes a linear system by a state vector $x$ that evolves under the input $u$ and determines the output $y$. Its eigenvalues decide whether it is stable;
the ranks of two matrices built from it decide whether the input can steer every state (**controllability**) and whether the output reveals every state (**observability**). A **PID controller**
computes an input from the error between a setpoint and the measured output: in proportion to it, to its integral, and to its rate of change. It is the most common feedback controller in industry. The
**Kalman filter** runs a state-space model alongside the real system, correcting its state with each noisy measurement by just enough to minimise the estimation error. It is the standard way to track,
navigate and fuse sensors. All three are stream operators in the library.

## Where it is used

Feedback control and state estimation sit under most of the machines that move or regulate something.

- **PID controllers.** Thermostats, cruise control, motor speed drives and chemical-process loops are mostly PID loops, tuned by the rules of this entry.
- **Kalman filter.** The filter estimates a state from noisy measurements; it was used in the Apollo navigation computers and is now in every GPS receiver, drone autopilot, phone motion tracker and robot localisation stack.
- **Controllability and observability.** These tests tell a designer, before any hardware exists, whether the sensors and actuators chosen can actually steer or see the system.

## History

Nicolas Minorsky (1922) analysed automatic ship steering and arrived at three-term (PID) control; pneumatic PID controllers spread through process industries in the 1930s, and
John Ziegler and Nathaniel Nichols (1942) gave the first tuning rules. Rudolf Kálmán (1960) recast control theory in state-space form, introducing controllability and observability, and in the
same year published the discrete-time filter that bears his name. Stanley Schmidt at NASA Ames adapted it for the Apollo navigation computer; it has since become ubiquitous, from GPS receivers to
radar trackers.

## The idea

### State-space models

A dynamic system has memory: its output depends on past inputs as well as the present one. The
**state** $x$ is a vector that summarises everything about the past that matters for the future
(for a moving object, its position and velocity, say). A linear **state-space model** says how
the state evolves under an input $u$ and what output $y$ is observed. The standard model is

$$
x[k+1] = Ax[k] + Bu[k], \qquad y[k] = Cx[k] + Du[k],
$$

where $A$ describes how the state evolves by itself, $B$ how the input acts on it, and $C$ and $D$
how the state and the input appear in the output. [`StateSpace::new_standard`](../../api/lib_jsl_dsp/discrete/controls/state_space/struct.StateSpace.html#method.new_standard)
builds exactly this model: each [`step`](../../api/lib_jsl_dsp/discrete/controls/state_space/struct.StateSpace.html#method.step) reads the output from the current state, then updates it.

The older constructor [`StateSpace::new`](../../api/lib_jsl_dsp/discrete/controls/state_space/struct.StateSpace.html#method.new) keeps the ordering of the C++ code the library grew from: it
updates the state first and reads the output from the new one, $y[k] = Cx[k+1] + Du[k]$. Substituting
$x[k+1]$ shows that this is the standard model with $C' = CA$ and $D' = CB + D$, and `to_standard`
performs that conversion. The reverse is not always possible: recovering $C$ from $C' = CA$ needs
$A$ to be invertible, which is why a model from a textbook or from SciPy should be entered with
`new_standard`. Three questions are asked of such a model.

- **Is it stable?** Without input, $x[k] = A^kx[0]$. Along an eigenvector of $A$ the state is
  multiplied by the eigenvalue at each step, so it decays to zero for every $x[0]$ exactly when
  every eigenvalue of $A$ (the **poles** of the system) lies strictly inside the unit circle:
  `is_stable`.
- **Is it controllable?** Can the input drive the state anywhere? An input applied now affects
  the state through $B$; one step later that effect has become $AB$, then $A^2B$, and so on. The
  reachable states are the combinations of these, so the system is controllable when the
  **controllability matrix** $[B \; AB \; \cdots \; A^{n-1}B]$ has rank $n$, the dimension of the
  state.
- **Is it observable?** Can the state be deduced from the outputs? The output shows the state
  through $C$ now, $CA$ a step later, and so on, so the system is observable when the stacked
  **observability matrix** of $C, CA, \ldots, CA^{n-1}$ has rank $n$. The library computes ranks from the
[singular values](../linear_algebra/svd.md).

### PID control

A **controller** adjusts the input $u$ of a system (the "plant") so that its output $y$ follows
a desired value, the **setpoint** $r$. The PID controller is by far the most widely used. It
needs no model of the plant, only the error, and combines three responses to it. With error $e(t) = r - y(t)$,

$$
u(t) = K_pe(t) + K_i\int_0^te\,d\tau - K_d\frac{d y_f}{dt}.
$$

The proportional term acts on the present error. Alone, it leaves a steady-state error: on a plant of unit DC gain, $K_p = 2$ settles at $2/3$ of the setpoint. The integral term
accumulates until the error is zero. The derivative term damps the response by anticipating it. The library differentiates the measurement, not the error, so a setpoint step does not
produce a spike (**derivative kick**), and it low-pass filters the measurement first (a Butterworth biquad at 0.1 cycles per sample) to limit the noise the derivative amplifies:

![PID step responses](../generated/comms/pid_steps.svg)

<p class="caption" id="fig-16-13"><strong>Figure 16.13.</strong> PID step responses.</p>

### Integrator windup

A real actuator saturates. While it does, the error persists and the integral keeps growing, so when the output finally reaches the setpoint the integral is far too large and drives
an overshoot. **Anti-windup** by conditional integration stops the integral while the output is saturated and the error pushes further into the limit:

![PID windup](../generated/comms/pid_windup.svg)

<p class="caption" id="fig-16-14"><strong>Figure 16.14.</strong> PID windup.</p>

### The Kalman filter

The Kalman filter estimates the state of a system from noisy measurements. It has two sources
of information, a model that predicts how the state evolves and measurements that observe it
imperfectly, and it combines them, trusting each in proportion to its reliability.

The filter assumes the model $x_k = Fx_{k-1} + Bu_k + w_k$, $z_k = Hx_k + v_k$. The **process noise**
$w$, with covariance $Q$, represents what the model does not capture; the **measurement noise**
$v$, with covariance $R$, the inaccuracy of the sensor. Both are assumed white and Gaussian. The
filter keeps a state estimate $\hat x$ and also the covariance $P$ of its error, a running
account of how uncertain the estimate is. Each step first **predicts**: the estimate is advanced
by the model, and its uncertainty grows, both because the old uncertainty is carried forward
and because process noise is added,

$$
\hat x^- = F\hat x + Bu, \qquad P^- = FPF^* + Q,
$$

and then **updates** with the measurement,

$$
S = HP^-H^* + R, \qquad K = P^-H^*S^{-1}, \qquad \hat x = \hat x^- + K(z - H\hat x^-), \qquad P = (I - KH)P^-.
$$

The **innovation** $z - H\hat x^-$ is the difference between the measurement and what the
prediction said it would be; $S$ is its covariance. The estimate is corrected by a fraction $K$
of the innovation, the **Kalman gain**. For a single measured quantity the gain is
$P^-/(P^- + R)$: close to 1 when the prediction is much less certain than the measurement, so
the measurement is believed, and close to 0 in the opposite case, so it is nearly ignored. The
last formula records that the measurement has reduced the uncertainty. For a linear Gaussian model, $\hat x$ is the exact conditional mean of the state given all the measurements, and for any noise it is the best linear estimate.
Estimating a constant ($F = H = 1$, $Q = 0$) gives the running average, as the example below shows. Tracking a constant-velocity target from position measurements alone recovers the velocity too:

![Kalman tracking](../generated/comms/kalman_track.svg)

<p class="caption" id="fig-16-15"><strong>Figure 16.15.</strong> Kalman tracking.</p>

{{#include ../generated/comms/kalman_facts.md}} The **normalised estimation error squared** $e^*P^{-1}e$ checks the filter's honesty: if the model is right, it averages the state dimension. Here the
simulation's discretised acceleration noise differs slightly from the filter's $Q$, hence the small excess.

### Checking against SciPy

A model built with `new_standard` is SciPy's model with the same matrices; one built with `new` is SciPy's model $(A, B, CA, CB + D)$. Simulating both with `scipy.signal.dlsim` (SciPy 1.17.1, references from `book/generator/data/make_controls_refs.py`) reproduces the library's outputs:

<p class="caption" id="tab-16-4"><strong>Table 16.4.</strong> Control and estimation routines against SciPy.</p>

{{#include ../generated/comms/scipy_controls.md}}

## Algorithm

**State-space model.** `step(u)` in the standard convention: compute the output $y = Cx + Du$
from the current state, then update the state $x \leftarrow Ax + Bu$ (with `new`, the two are
done in the other order). Stability: compute the eigenvalues of $A$ and
check that all have magnitude below 1. Controllability and observability: build the matrix
$[B\ AB\ \cdots\ A^{n-1}B]$ (or its counterpart from $C$) column block by column block, and
count its singular values above a tolerance.

**PID controller**, for each sample with setpoint $r$, measurement $y$ and time step
$\Delta t$:

1. compute the error $e = r - y$ and the proportional term $K_pe$;
2. add $e\,\Delta t$ to the integral, and form the integral term $K_i$ times it;
3. pass the measurement through the low-pass filter, and form the derivative term $-K_d$
   times the difference of the filtered measurement from its previous value, divided by
   $\Delta t$;
4. add the three terms, and clip the sum to the actuator's limits;
5. **anti-windup**: if the sum was clipped, and the error has the sign that would push it
   further beyond the limit, undo the addition made to the integral in step 2.

**Kalman filter**, for each time step with control $u$ and measurement $z$.

1. **Predict**: $\hat x^- = F\hat x + Bu$ and $P^- = FPF^* + Q$.
2. **Innovation**: $\nu = z - H\hat x^-$, with covariance $S = HP^-H^* + R$.
3. **Gain**: solve $KS = P^-H^*$ for $K$ (a linear solve; $S$ is not inverted explicitly).
4. **Update**: $\hat x = \hat x^- + K\nu$ and $P = (I - KH)P^-$.

With $n$ states and $m$ measurements, a step costs $O(n^3 + m^3)$.

## Implementation

```rust,ignore
{{#include ../../../crates/dsp/src/discrete/controls/state_space.rs:step}}
```

```rust,ignore
{{#include ../../../crates/dsp/src/discrete/controls/pid.rs:pid}}
```

```rust,ignore
{{#include ../../../crates/dsp/src/discrete/controls/kalman.rs:kalman}}
```

- The matrices are complex (`C2D`), so the same code handles real and complex systems; the covariance uses conjugate transposes.
- The gain is found by solving with $S$, not inverting it.
- The covariance update uses the short form $(I - KH)P^-$. The longer **Joseph form** $(I - KH)P^-(I - KH)^* + KRK^*$ keeps $P$ symmetric and positive definite under rounding, and is worth using in long or ill-conditioned runs.
- The control input $u$ is set with `set_control_input` and held until changed; the observation model can also change between measurements.
- PID gains, setpoint, limits and anti-windup can all be changed at run time; `None` disables a term.

## In practice

```rust,ignore
{{#include ../../../crates/dsp/examples/dsp_controls.rs}}
```

```text
poles [0.9750+0.1392i, 0.9750-0.1392i], stable true, controllable true, observable true
PI loop output after 20 s: 0.9999 (setpoint 1)
Kalman estimate 5.0359, sample mean 5.0375, variance 0.0312 (0.25 / 8 = 0.03125)
```

With a broad prior ($P_0 = 100$), the Kalman estimate of a constant is nearly the sample mean, and its variance is $R/n$.

**Strengths**

- One state-space type for simulation and structural analysis; a PID with derivative filtering, output limits and anti-windup.
- A general complex Kalman filter with control inputs and time-varying observation models.

**Weaknesses**

- Linear models only: no extended or unscented Kalman filter. Continuous-time models, their discretisation and pole placement are in
  [Continuous-time systems](continuous-time.md).
- No automatic PID tuning; the derivative filter's cutoff is fixed relative to the sample rate.

## Exercises

1. Show that $x[k] = A^kx[0]$ decays for every $x[0]$ if and only if all eigenvalues of $A$ lie inside the unit circle.
2. Show that a system is controllable if and only if any state can be reached from zero in $n$ steps.
3. For the plant $1/(\tau s + 1)$ under proportional control, find the closed-loop steady-state error and time constant.
4. Derive the scalar Kalman filter for a constant observed in noise, and show that with $P_0 \to \infty$ it is the running mean with $P_n = R/n$.
5. Find the steady-state Kalman gain for the constant-velocity model and compare it with the α-β filter of the [pulse tracker](radar.md#finding-and-tracking-a-pulse).

<details>
<summary>Hints and answers</summary>

1. Write $A = V\Lambda V^{-1}$ so $A^k = V\Lambda^kV^{-1}$, which tends to zero for every initial state iff $|\lambda_i| < 1$ for all $i$ (for a defective matrix use the Jordan form: terms $k^m\lambda^k$ still decay iff $|\lambda| < 1$).
2. By Cayley-Hamilton, $A^k$ for $k \ge n$ is a combination of $I, \ldots, A^{n-1}$, so states reachable in any number of steps are reachable in $n$ steps, and the reachable set is the range of $[B\ A B\ \cdots\ A^{n-1}B]$.
3. With $C = K_p$ and plant $1/(\tau s + 1)$ the closed loop is $K_p/(\tau s + 1 + K_p)$: a time constant $\tau/(1 + K_p)$ and a steady-state error of $1/(1 + K_p)$ for a unit step, never zero for finite $K_p$.
4. For $x_{k+1} = x_k$ observed as $z_k = x_k + v_k$, the Kalman gain is $K_n = P_{n-1}/(P_{n-1} + R)$ and $1/P_n = 1/P_{n-1} + 1/R$. With $1/P_0 \to 0$, $1/P_n = n/R$, so $P_n = R/n$ and $\hat x_n$ is the running mean.
5. Solve the discrete algebraic Riccati equation for the constant-velocity model (with [`solve_discrete_are`](../linear_algebra/matrix-equations.md#riccati-equations)); the resulting position and velocity gains $(K_1, K_2)$ play the roles of $\alpha$ and $\beta/T$ in the α-β filter, and the relation depends on the ratio of process to measurement noise.

</details>

## Further reading

- K. J. Åström and R. M. Murray, *Feedback Systems: An Introduction for Scientists and Engineers*, 2nd ed., Princeton University Press, 2021.
- R. E. Kalman, "A new approach to linear filtering and prediction problems", *Journal of Basic Engineering* 82 (1960) 35–45.
- K. J. Åström and T. Hägglund, *Advanced PID Control*, ISA, 2006.
- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
