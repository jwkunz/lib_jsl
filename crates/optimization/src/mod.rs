//! Optimisation: one-dimensional, gradient-based, derivative-free, least-squares, constrained,
//! linear, dynamic and stochastic methods.
//!
//! See the book chapter [Optimisation](https://jwkunz.github.io/lib_jsl/book/optimization/index.html).

pub mod conjugate_gradient;
pub mod bounded;
pub mod constrained;
pub mod differential_evolution;
pub mod dynamic_programming;
pub mod golden_section_search;
pub mod gradient_descent;
pub mod least_squares;
pub mod line_search;
pub mod nelder_mead_method;
pub mod particle_swarm;
pub mod newton_raphson_method;
pub mod optimization_traits;
pub mod simulated_annealing;
pub mod linear_programming;
pub mod powells_method;
pub mod quasi_newton;
pub mod assignment;
pub mod trust_region;
pub mod global;
pub mod isotonic;
pub mod finite_differences;
pub mod brute;
pub mod milp;
pub mod tnc;
pub mod cobyla;
pub mod trust_constr;
pub mod qap;
pub mod shgo;
pub mod cobyqa;
pub mod slsqp;
