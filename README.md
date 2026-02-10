PCA Dimensionality Reduction Tool
A comprehensive web-based tool for understanding and applying Principal Component Analysis (PCA) for dimensionality reduction. Built with pure HTML, CSS, and JavaScript with full functionality for feature compression and variance trade-off analysis.
Overview
This interactive tool demonstrates how PCA solves the curse of dimensionality by reducing feature count while preserving maximum variance. Perfect for learning data science concepts, machine learning preprocessing, and understanding the variance-accuracy trade-off.
Features
Core Functionality

Dataset Loading: Built-in Sklearn Digits Dataset (8x8 images) and custom CSV upload support
Feature Scaling: StandardScaler implementation for proper PCA performance
PCA Analysis: Apply PCA with multiple component configurations (2, 10, 30, 50, etc.)
Variance Tracking: Real-time explained variance ratio calculation and visualization
2D Visualization: Interactive scatter plots showing class separation in reduced space
Model Training: Logistic Regression implementation for accuracy comparison
Performance Comparison: Side-by-side comparison of original vs PCA-reduced dataset accuracy

Visualizations

Explained Variance Bar Chart: Shows variance captured by each principal component
Cumulative Variance Line Chart: Helps choose optimal number of components
PCA 2D Scatter Plot: Visualizes data separation in reduced dimensional space
Accuracy Comparison Chart: Compares model performance across different PCA configurations
<img width="1145" height="945" alt="Screenshot 2026-02-10 142116" src="https://github.com/user-attachments/assets/fd88ecd1-ec9d-4729-bc4b-25aa3be381d7" />
<img width="1079" height="938" alt="Screenshot 2026-02-10 142149" src="https://github.com/user-attachments/assets/a0bfd2a5-f7af-4389-95d4-3df139e32e3d" />
<img width="1126" height="815" alt="Screenshot 2026-02-10 142209" src="https://github.com/user-attachments/assets/99055339-5db6-4116-88c3-040215f56674" />


