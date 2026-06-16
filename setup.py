from setuptools import setup, find_packages

setup(
    name="fake-news-detection",
    version="1.0.0",
    description="Fake News Detection using Machine Learning",
    author="B. Anadhyanth",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "nltk",
        "joblib"
    ]
)