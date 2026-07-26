# Citi-risk-VaR-modeling
A Python backtesting engine for 99% Value at Risk. Comparing standard Gaussian models against a Cauchy distribution (derived via arctangent calculus II) using daily Citigroup equity data to analyze fat-tail risk during market shocks.

# Heavy-Tailed Financial Risk Modeling: Value at Risk (VaR) Analysis
**Author:** Youssef Alami Yadri  
**Institution:** Baruch College, CUNY — Financial Mathematics  
**Stack:** Python (`numpy`, `scipy`, `pandas`, `matplotlib`, `yfinance`)  

---

## Executive Summary
Standard risk management tools often rely on the assumption that financial asset returns follow a Normal (Gaussian) distribution. However, real-world financial markets display heavy tails ("fat tails"), meaning extreme crashes and black swan events occur far more frequently than a Gaussian model predicts.

This project evaluates daily market risk for **Citigroup (`C`)** over a 10-year period (2015–2026). It constructs a 99% Value at Risk (VaR) framework comparing a Gaussian model against a heavy-tailed **Cauchy distribution**, which is mathematically derived from the normalized derivative of the **arctangent function**.

---

## Theoretical Foundation & Calculus

### 1. Deriving the Cauchy PDF from Arctangent
In probability theory, the area under a Probability Density Function (PDF) across all real numbers must integrate to $1$:

$$\int_{-\infty}^{\infty} f(x) \, dx = 1$$

Taking the derivative of the arctangent function $\arctan(x)$ gives:

$$\frac{d}{dx}\arctan(x) = \frac{1}{1+x^2}$$

Integrating this derivative across all real numbers yields $\pi$:

$$\int_{-\infty}^{\infty} \frac{1}{1+x^2} \, dx = \left[ \arctan(x) \right]_{-\infty}^{\infty} = \frac{\pi}{2} - \left(-\frac{\pi}{2}\right) = \pi$$

By applying a normalizing constant of $\frac{1}{\pi}$, we derive the PDF of the standard **Cauchy Distribution**:

$$f(x) = \frac{1}{\pi(1+x^2)}$$

### 2. Gaussian vs. Heavy-Tailed Decay
* **Gaussian Tail Decay:** $e^{-x^2}$ (Exponentially fast decay; makes extreme losses statistically "impossible").
* **Cauchy Tail Decay:** $\frac{1}{x^2}$ (Polynomial decay; respects the non-zero probability of market panics).

---

## Empirical Results & Backtesting

Using 10+ years of daily log returns for Citigroup (`C`), both models were fitted and backtested at a **99% confidence level** (expected breach rate of $\sim 1.00\%$ or ~27 trading days).

| Metric | Historical (Actual) | Gaussian (Normal) Model | Cauchy ($\arctan$ Derivative) Model |
| :--- | :--- | :--- | :--- |
| **99% Daily VaR Cutoff** | **-5.60%** | **-4.76%** | **-28.39%** |
| **Total Breaches (Out of 2,765 Days)** | N/A | **42 Days** | **0 Days** |
| **Actual Breach Rate** | ~1.00% | **1.52%** | **0.00%** |
| **Model Performance** | Ground Truth | **Underestimated Risk by 15.0%** | **Over-penalized Tail Risk** |

---

## Key Takeaways for Risk Desks

1. **Gaussian Failure:** The Normal model was breached **1.52% of the time** instead of the targeted **1.00%**, exceeding acceptable risk parameters by over 55%. Relying on Gaussian VaR leaves a capital markets desk undercapitalized during market shocks.
2. **Cauchy Over-Penalization:** The Cauchy distribution's heavy tails (and infinite variance) over-correct for tail risk, setting a daily loss threshold of **-28.39%**. While safe, enforcing capital requirements based on this model would tie up excessive cash reserves.
3. **Quantitative Solution:** Modern quantitative risk architecture relies on intermediate distributions (such as Student's t-distributions or Extreme Value Theory) that sit between Gaussian underestimation and Cauchy extreme bounds.

---

## Project Visualizations
*(Include a screenshot of your Matplotlib output graph here!)*

```text
![Citi Return Distribution vs Risk Models](citi_var_plot.png)
