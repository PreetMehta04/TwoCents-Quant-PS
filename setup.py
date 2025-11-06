from setuptools import setup, find_packages

setup(
    name="multi_alpha_trading_system",
    version="1.0.0",
    description="Event-Driven Multi-Alpha Trading System with Perfect Replication",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        'numpy>=1.24.3',
        'pandas>=2.0.3',
        'scipy>=1.11.1',
        'ccxt>=4.0.0',
        'ib_insync>=0.9.86',
        'kiteconnect>=4.2.0',
        'pyarrow>=12.0.1',
        'statsmodels>=0.14.0',
        'quantstats>=0.0.62',
        'optuna>=3.3.0',
        'pyyaml>=6.0.1',
        'loguru>=0.7.0',
        'python-dotenv>=1.0.0',
        'sqlalchemy>=2.0.19',
        'pytest>=7.4.0',
        'matplotlib>=3.7.2',
        'seaborn>=0.12.2'
    ],
    python_requires='>=3.8',
    entry_points={
        'console_scripts': [
            'multi-alpha=main:main',
        ],
    },
)