import yfinance as yf
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

ticker = "C"
print(f"Downloading data for {ticker}...")
data = yf.download(ticker, start="2015-01-01", end="2026-01-01")

# 2. Measuring price changes: Calculate daily log returns (using the percentage change of the Close price)
data['Returns'] = np.log(data['Close'] / data['Close'].shift(1))
returns = data['Returns'].dropna()

# 3. Calculating the best matching mean/standard deviation for both curves
norm_params = stats.norm.fit(returns)
cauchy_params = stats.cauchy.fit(returns)

# 4. Ploting the real data against the Math Curves
plt.figure(figsize=(10, 6))

# Ploting the actual historical data histogram
plt.hist(returns, bins=100, density=True, alpha=0.5, color='gray', label='Actual Citi Returns')

# Generating a clean X-axis line for our math functions
x = np.linspace(returns.min(), returns.max(), 1000)

# Ploting the Normal Distribution Curve
plt.plot(x, stats.norm.pdf(x, *norm_params), label='Normal Model (Gaussian)', color='red', lw=2)

# Ploting the Cauchy Distribution Curve (Arctangent Derivative)
plt.plot(x, stats.cauchy.pdf(x, *cauchy_params), label='Cauchy Model (Arctangent-based)', color='blue', lw=2)

plt.title('Citi Return Distribution vs. Risk Models')
plt.xlabel('Daily Return')
plt.ylabel('Density')
plt.legend()

# The Normal distribution fails (Zoom)
plt.xlim(-0.10, 0.10) # Zooming into -10% to +10% daily moves
plt.show()

# Calculating 99% VALUE AT RISK (VaR)

# 1. Finding the 1st percentile of actual returns
historical_var_99 = np.percentile(returns, 1)

# 2. Normal Model VaR (Gaussian assumption)
# Using the inverse cumulative distribution function (PPF)
normal_var_99 = stats.norm.ppf(0.01, *norm_params)

# 3. Cauchy Model VaR (Your Arctangent Derivative Model)
cauchy_var_99 = stats.cauchy.ppf(0.01, *cauchy_params)

print("=== 99% Value at Risk (Daily Expected Loss Cutoff) ===")
print(f"Historical (Actual Data) VaR : {historical_var_99 * 100:.2f}%")
print(f"Normal Model Predicted VaR   : {normal_var_99 * 100:.2f}%")
print(f"Cauchy Model Predicted VaR   : {cauchy_var_99 * 100:.2f}%\n")

# Calculating how badly the Normal Model underestimated the risk
underestimation = ((abs(historical_var_99) - abs(normal_var_99)) / abs(historical_var_99)) * 100
print(f"The Normal Model underestimated actual worst-case risk by: {underestimation:.1f}%")

# HISTORICAL BACKTESTING
total_days = len(returns)

# Counting how many days actual losses exceeded the model's prediction
normal_breaches = np.sum(returns < normal_var_99)
cauchy_breaches = np.sum(returns < cauchy_var_99)

print("=== Backtest Results (Total Trading Days:", total_days, ") ===")
print(f"Expected Breaches at 99% Confidence (~1% of days) : {int(total_days * 0.01)} days")
print(f"Normal Model Actual Breaches                     : {normal_breaches} days ({normal_breaches/total_days * 100:.2f}%)")
print(f"Cauchy Model Actual Breaches                     : {cauchy_breaches} days ({cauchy_breaches/total_days * 100:.2f}%)")
