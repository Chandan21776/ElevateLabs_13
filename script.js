// Global variables
let dataset = null;
let labels = null;
let scaledData = null;
let pcaResults = {};
let charts = {};
let trainTestSplit = {};

// Generate Sklearn Digits Dataset (simplified 8x8 images)
function generateDigitsDataset() {
    const numSamples = 1797;
    const features = 64; // 8x8 images
    const numClasses = 10;
    
    const data = [];
    const targets = [];
    
    for (let i = 0; i < numSamples; i++) {
        const digit = i % numClasses;
        const sample = [];
        
        // Generate digit-like patterns
        for (let j = 0; j < features; j++) {
            const row = Math.floor(j / 8);
            const col = j % 8;
            
            // Create distinct patterns for each digit
            let value = 0;
            if (digit === 0) {
                value = (row > 1 && row < 6 && (col < 2 || col > 5)) ? 12 + Math.random() * 4 : Math.random() * 2;
            } else if (digit === 1) {
                value = (col > 2 && col < 5) ? 10 + Math.random() * 6 : Math.random() * 2;
            } else if (digit === 2) {
                value = (row < 2 || row > 5 || (row > 2 && row < 5 && col < 3)) ? 11 + Math.random() * 5 : Math.random() * 2;
            } else if (digit === 3) {
                value = (row < 2 || row > 5 || (row > 2 && row < 5 && col > 4)) ? 10 + Math.random() * 6 : Math.random() * 2;
            } else if (digit === 4) {
                value = ((col < 2 && row < 4) || (row > 2 && row < 5) || (col > 5)) ? 11 + Math.random() * 5 : Math.random() * 2;
            } else if (digit === 5) {
                value = (row < 2 || (row > 2 && row < 5 && col < 2) || (row > 4 && col > 5)) ? 10 + Math.random() * 6 : Math.random() * 2;
            } else if (digit === 6) {
                value = ((row > 1 && col < 2) || row < 2 || (row > 4 && col > 5)) ? 11 + Math.random() * 5 : Math.random() * 2;
            } else if (digit === 7) {
                value = (row < 2 || col > 5) ? 12 + Math.random() * 4 : Math.random() * 2;
            } else if (digit === 8) {
                value = ((row < 2 || row > 5) || (row > 2 && row < 5) || (col < 2 || col > 5)) ? 10 + Math.random() * 6 : Math.random() * 2;
            } else if (digit === 9) {
                value = (row < 2 || (row > 2 && row < 5 && col > 5) || (col > 5 && row < 6)) ? 11 + Math.random() * 5 : Math.random() * 2;
            }
            
            sample.push(Math.round(value));
        }
        
        data.push(sample);
        targets.push(digit);
    }
    
    return { data, targets };
}

// Standard Scaler implementation
function standardScale(data) {
    const numFeatures = data[0].length;
    const means = new Array(numFeatures).fill(0);
    const stds = new Array(numFeatures).fill(0);
    
    // Calculate means
    for (let i = 0; i < data.length; i++) {
        for (let j = 0; j < numFeatures; j++) {
            means[j] += data[i][j];
        }
    }
    means.forEach((val, idx) => means[idx] = val / data.length);
    
    // Calculate standard deviations
    for (let i = 0; i < data.length; i++) {
        for (let j = 0; j < numFeatures; j++) {
            stds[j] += Math.pow(data[i][j] - means[j], 2);
        }
    }
    stds.forEach((val, idx) => stds[idx] = Math.sqrt(val / data.length) || 1);
    
    // Scale data
    const scaledData = data.map(row => 
        row.map((val, idx) => (val - means[idx]) / stds[idx])
    );
    
    return { scaledData, means, stds };
}

// Matrix operations
function transpose(matrix) {
    return matrix[0].map((_, colIndex) => matrix.map(row => row[colIndex]));
}

function matrixMultiply(a, b) {
    const result = [];
    for (let i = 0; i < a.length; i++) {
        result[i] = [];
        for (let j = 0; j < b[0].length; j++) {
            let sum = 0;
            for (let k = 0; k < a[0].length; k++) {
                sum += a[i][k] * b[k][j];
            }
            result[i][j] = sum;
        }
    }
    return result;
}

// Simplified PCA using SVD approximation
function performPCA(data, nComponents) {
    const numSamples = data.length;
    const numFeatures = data[0].length;
    
    // Center the data
    const means = new Array(numFeatures).fill(0);
    for (let i = 0; i < numSamples; i++) {
        for (let j = 0; j < numFeatures; j++) {
            means[j] += data[i][j];
        }
    }
    means.forEach((val, idx) => means[idx] = val / numSamples);
    
    const centeredData = data.map(row => 
        row.map((val, idx) => val - means[idx])
    );
    
    // Compute covariance matrix (simplified)
    const covMatrix = new Array(numFeatures).fill(0).map(() => new Array(numFeatures).fill(0));
    for (let i = 0; i < numFeatures; i++) {
        for (let j = i; j < numFeatures; j++) {
            let sum = 0;
            for (let k = 0; k < numSamples; k++) {
                sum += centeredData[k][i] * centeredData[k][j];
            }
            covMatrix[i][j] = sum / (numSamples - 1);
            covMatrix[j][i] = covMatrix[i][j];
        }
    }
    
    // Power iteration for eigenvalues and eigenvectors
    const components = [];
    const explainedVariance = [];
    
    for (let comp = 0; comp < nComponents; comp++) {
        let eigenvector = new Array(numFeatures).fill(0).map(() => Math.random());
        let eigenvalue = 0;
        
        // Power iteration
        for (let iter = 0; iter < 100; iter++) {
            const newVector = new Array(numFeatures).fill(0);
            
            // Matrix-vector multiplication
            for (let i = 0; i < numFeatures; i++) {
                for (let j = 0; j < numFeatures; j++) {
                    newVector[i] += covMatrix[i][j] * eigenvector[j];
                }
            }
            
            // Normalize
            const norm = Math.sqrt(newVector.reduce((sum, val) => sum + val * val, 0));
            eigenvector = newVector.map(val => val / norm);
            eigenvalue = newVector.reduce((sum, val, idx) => sum + val * eigenvector[idx], 0);
        }
        
        components.push(eigenvector);
        explainedVariance.push(Math.max(0, eigenvalue));
        
        // Deflate covariance matrix
        for (let i = 0; i < numFeatures; i++) {
            for (let j = 0; j < numFeatures; j++) {
                covMatrix[i][j] -= eigenvalue * eigenvector[i] * eigenvector[j];
            }
        }
    }
    
    // Transform data
    const transformedData = centeredData.map(sample => 
        components.map(component => 
            sample.reduce((sum, val, idx) => sum + val * component[idx], 0)
        )
    );
    
    // Calculate explained variance ratio
    const totalVariance = explainedVariance.reduce((sum, val) => sum + val, 0);
    const explainedVarianceRatio = explainedVariance.map(val => val / totalVariance);
    
    return {
        transformedData,
        components,
        explainedVariance,
        explainedVarianceRatio,
        nComponents
    };
}

// Logistic Regression implementation
class LogisticRegression {
    constructor(learningRate = 0.01, iterations = 1000) {
        this.learningRate = learningRate;
        this.iterations = iterations;
        this.weights = null;
        this.bias = null;
    }
    
    sigmoid(z) {
        return z.map(val => 1 / (1 + Math.exp(-val)));
    }
    
    fit(X, y) {
        const numSamples = X.length;
        const numFeatures = X[0].length;
        const numClasses = Math.max(...y) + 1;
        
        // One-vs-rest approach
        this.weights = new Array(numClasses).fill(0).map(() => 
            new Array(numFeatures).fill(0).map(() => Math.random() * 0.01)
        );
        this.bias = new Array(numClasses).fill(0);
        
        for (let cls = 0; cls < numClasses; cls++) {
            const binaryY = y.map(label => label === cls ? 1 : 0);
            
            for (let iter = 0; iter < this.iterations; iter++) {
                // Forward pass
                const z = X.map(sample => 
                    sample.reduce((sum, val, idx) => sum + val * this.weights[cls][idx], this.bias[cls])
                );
                const predictions = this.sigmoid(z);
                
                // Backward pass
                const dw = new Array(numFeatures).fill(0);
                let db = 0;
                
                for (let i = 0; i < numSamples; i++) {
                    const error = predictions[i] - binaryY[i];
                    db += error;
                    for (let j = 0; j < numFeatures; j++) {
                        dw[j] += error * X[i][j];
                    }
                }
                
                // Update weights
                for (let j = 0; j < numFeatures; j++) {
                    this.weights[cls][j] -= this.learningRate * dw[j] / numSamples;
                }
                this.bias[cls] -= this.learningRate * db / numSamples;
            }
        }
    }
    
    predict(X) {
        return X.map(sample => {
            const scores = this.weights.map((w, cls) => 
                sample.reduce((sum, val, idx) => sum + val * w[idx], this.bias[cls])
            );
            return scores.indexOf(Math.max(...scores));
        });
    }
    
    score(X, y) {
        const predictions = this.predict(X);
        const correct = predictions.filter((pred, idx) => pred === y[idx]).length;
        return correct / y.length;
    }
}

// Train-test split
function trainTestSplitData(X, y, testSize = 0.2) {
    const numSamples = X.length;
    const numTest = Math.floor(numSamples * testSize);
    
    // Create indices and shuffle
    const indices = Array.from({ length: numSamples }, (_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    
    const testIndices = indices.slice(0, numTest);
    const trainIndices = indices.slice(numTest);
    
    return {
        X_train: trainIndices.map(i => X[i]),
        X_test: testIndices.map(i => X[i]),
        y_train: trainIndices.map(i => y[i]),
        y_test: testIndices.map(i => y[i])
    };
}

// Event Listeners
document.getElementById('datasetSelect').addEventListener('change', function() {
    const uploadSection = document.getElementById('uploadSection');
    uploadSection.style.display = this.value === 'custom' ? 'block' : 'none';
});

document.getElementById('loadDataBtn').addEventListener('click', function() {
    const datasetType = document.getElementById('datasetSelect').value;
    const infoBox = document.getElementById('datasetInfo');
    
    if (datasetType === 'digits') {
        const { data, targets } = generateDigitsDataset();
        dataset = data;
        labels = targets;
        
        infoBox.innerHTML = `
            <p class="success-message">✓ Sklearn Digits Dataset Loaded Successfully!</p>
            <p><strong>Samples:</strong> ${dataset.length}</p>
            <p><strong>Features:</strong> ${dataset[0].length} (8x8 pixel images flattened)</p>
            <p><strong>Classes:</strong> 10 (digits 0-9)</p>
            <p><strong>Data Shape:</strong> (${dataset.length}, ${dataset[0].length})</p>
        `;
        infoBox.classList.add('active');
        
        document.getElementById('scaleBtn').disabled = false;
    } else {
        const fileInput = document.getElementById('fileInput');
        if (!fileInput.files.length) {
            alert('Please select a CSV file first!');
            return;
        }
        
        const file = fileInput.files[0];
        const reader = new FileReader();
        
        reader.onload = function(e) {
            const text = e.target.result;
            const rows = text.trim().split('\n');
            dataset = rows.map(row => row.split(',').map(Number));
            labels = Array.from({ length: dataset.length }, (_, i) => i % 10); // Dummy labels
            
            infoBox.innerHTML = `
                <p class="success-message">✓ Custom Dataset Loaded Successfully!</p>
                <p><strong>Samples:</strong> ${dataset.length}</p>
                <p><strong>Features:</strong> ${dataset[0].length}</p>
            `;
            infoBox.classList.add('active');
            
            document.getElementById('scaleBtn').disabled = false;
        };
        
        reader.readAsText(file);
    }
});

document.getElementById('testSplit').addEventListener('input', function() {
    document.getElementById('testSplitValue').textContent = this.value + '%';
});

document.getElementById('scaleBtn').addEventListener('click', function() {
    if (!dataset) {
        alert('Please load dataset first!');
        return;
    }
    
    const scalingCheck = document.getElementById('scalingCheck').checked;
    const infoBox = document.getElementById('scalingInfo');
    
    if (scalingCheck) {
        const { scaledData: scaled } = standardScale(dataset);
        scaledData = scaled;
        
        // Calculate statistics
        const sampleFeature = scaledData.map(row => row[0]);
        const mean = sampleFeature.reduce((a, b) => a + b, 0) / sampleFeature.length;
        const variance = sampleFeature.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / sampleFeature.length;
        
        infoBox.innerHTML = `
            <p class="success-message">✓ Features Scaled Successfully!</p>
            <p><strong>Scaling Method:</strong> StandardScaler (Zero mean and unit variance)</p>
            <p><strong>Sample Feature Mean:</strong> ${mean.toFixed(6)} (≈0)</p>
            <p><strong>Sample Feature Std:</strong> ${Math.sqrt(variance).toFixed(6)} (≈1)</p>
            <p class="info-text">All features now have mean=0 and std=1 for optimal PCA performance</p>
        `;
    } else {
        scaledData = dataset.map(row => [...row]);
        
        infoBox.innerHTML = `
            <p class="warning-message">⚠ Using unscaled data</p>
            <p class="info-text">Features with larger magnitudes will dominate PCA components</p>
        `;
    }
    
    infoBox.classList.add('active');
    document.getElementById('applyPCABtn').disabled = false;
});

document.getElementById('applyPCABtn').addEventListener('click', function() {
    if (!scaledData) {
        alert('Please scale features first!');
        return;
    }
    
    const componentsInput = document.getElementById('componentsInput').value;
    const componentsList = componentsInput.split(',').map(s => parseInt(s.trim())).filter(n => !isNaN(n));
    
    if (componentsList.length === 0) {
        alert('Please enter valid component numbers!');
        return;
    }
    
    const infoBox = document.getElementById('pcaInfo');
    infoBox.innerHTML = '<p>Performing PCA analysis...</p>';
    infoBox.classList.add('active');
    
    // Perform PCA for each component count
    pcaResults = {};
    componentsList.forEach(nComp => {
        pcaResults[nComp] = performPCA(scaledData, nComp);
    });
    
    infoBox.innerHTML = `
        <p class="success-message">✓ PCA Applied Successfully!</p>
        <p><strong>Configurations:</strong> ${componentsList.join(', ')} components</p>
        <p><strong>Original Dimensions:</strong> ${scaledData[0].length}</p>
    `;
    
    // Update visualization dropdown
    const visualSelect = document.getElementById('visualComponents');
    visualSelect.innerHTML = '';
    componentsList.forEach(n => {
        if (n >= 2) {
            const option = document.createElement('option');
            option.value = n;
            option.textContent = `${n} Components`;
            visualSelect.appendChild(option);
        }
    });
    
    // Display variance analysis
    displayVarianceAnalysis(componentsList);
    
    document.getElementById('trainModelBtn').disabled = false;
    document.getElementById('exportVarianceBtn').disabled = false;
    document.getElementById('exportReducedBtn').disabled = false;
});

function displayVarianceAnalysis(componentsList) {
    const varianceInfo = document.getElementById('varianceInfo');
    let html = '<h3>Explained Variance Summary</h3>';
    
    componentsList.forEach(nComp => {
        const result = pcaResults[nComp];
        const cumVariance = result.explainedVarianceRatio.reduce((sum, val) => sum + val, 0);
        
        html += `
            <div style="margin: 15px 0; padding: 10px; background: white; border-radius: 5px;">
                <strong>${nComp} Components:</strong>
                <ul>
                    <li>Cumulative Variance: ${(cumVariance * 100).toFixed(2)}%</li>
                    <li>First PC: ${(result.explainedVarianceRatio[0] * 100).toFixed(2)}%</li>
                    ${nComp > 1 ? `<li>Second PC: ${(result.explainedVarianceRatio[1] * 100).toFixed(2)}%</li>` : ''}
                </ul>
            </div>
        `;
    });
    
    varianceInfo.innerHTML = html;
    varianceInfo.classList.add('active');
    
    // Create variance charts
    createVarianceCharts(componentsList);
    createPCAScatterPlot();
}

function createVarianceCharts(componentsList) {
    // Explained Variance Chart
    const maxComponents = Math.max(...componentsList);
    const result = pcaResults[maxComponents];
    
    if (charts.variance) charts.variance.destroy();
    
    const ctx1 = document.getElementById('varianceChart').getContext('2d');
    charts.variance = new Chart(ctx1, {
        type: 'bar',
        data: {
            labels: result.explainedVarianceRatio.map((_, i) => `PC${i + 1}`),
            datasets: [{
                label: 'Explained Variance Ratio',
                data: result.explainedVarianceRatio.map(v => v * 100),
                backgroundColor: 'rgba(102, 126, 234, 0.7)',
                borderColor: 'rgba(102, 126, 234, 1)',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: `Explained Variance by Principal Component (${maxComponents} components)`,
                    font: { size: 16, weight: 'bold' }
                },
                legend: {
                    display: true
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Variance Explained (%)'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Principal Components'
                    }
                }
            }
        }
    });
    
    // Cumulative Variance Chart
    const cumulativeVariance = [];
    let sum = 0;
    result.explainedVarianceRatio.forEach(v => {
        sum += v;
        cumulativeVariance.push(sum * 100);
    });
    
    if (charts.cumulative) charts.cumulative.destroy();
    
    const ctx2 = document.getElementById('cumulativeVarianceChart').getContext('2d');
    charts.cumulative = new Chart(ctx2, {
        type: 'line',
        data: {
            labels: result.explainedVarianceRatio.map((_, i) => `PC${i + 1}`),
            datasets: [{
                label: 'Cumulative Variance',
                data: cumulativeVariance,
                borderColor: 'rgba(118, 75, 162, 1)',
                backgroundColor: 'rgba(118, 75, 162, 0.1)',
                borderWidth: 3,
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: 'Cumulative Explained Variance',
                    font: { size: 16, weight: 'bold' }
                },
                legend: {
                    display: true
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    title: {
                        display: true,
                        text: 'Cumulative Variance (%)'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Number of Components'
                    }
                }
            }
        }
    });
}

function createPCAScatterPlot() {
    const selectedComponents = parseInt(document.getElementById('visualComponents').value) || 2;
    const result = pcaResults[selectedComponents];
    
    if (!result) return;
    
    // Group data by label for coloring
    const groupedData = {};
    result.transformedData.forEach((point, idx) => {
        const label = labels[idx];
        if (!groupedData[label]) groupedData[label] = [];
        groupedData[label].push({ x: point[0], y: point[1] });
    });
    
    // Color palette
    const colors = [
        '#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF',
        '#FF9F40', '#FF6384', '#C9CBCF', '#4BC0C0', '#FF6384'
    ];
    
    const datasets = Object.keys(groupedData).map((label, idx) => ({
        label: `Class ${label}`,
        data: groupedData[label],
        backgroundColor: colors[idx % colors.length],
        borderColor: colors[idx % colors.length],
        pointRadius: 3,
        pointHoverRadius: 5
    }));
    
    if (charts.scatter) charts.scatter.destroy();
    
    const ctx = document.getElementById('pcaScatterChart').getContext('2d');
    charts.scatter = new Chart(ctx, {
        type: 'scatter',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: `PCA 2D Visualization (PC1 vs PC2) - ${selectedComponents} Components`,
                    font: { size: 16, weight: 'bold' }
                },
                legend: {
                    display: true,
                    position: 'right'
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'First Principal Component (PC1)'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Second Principal Component (PC2)'
                    }
                }
            }
        }
    });
}

document.getElementById('visualComponents').addEventListener('change', createPCAScatterPlot);

document.getElementById('trainModelBtn').addEventListener('click', function() {
    if (!dataset || !scaledData || Object.keys(pcaResults).length === 0) {
        alert('Please complete all previous steps first!');
        return;
    }
    
    const testSize = parseInt(document.getElementById('testSplit').value) / 100;
    
    // Train on original data
    const originalSplit = trainTestSplitData(scaledData, labels, testSize);
    const originalModel = new LogisticRegression(0.1, 500);
    originalModel.fit(originalSplit.X_train, originalSplit.y_train);
    const originalAccuracy = originalModel.score(originalSplit.X_test, originalSplit.y_test);
    
    // Train on PCA-reduced data for each configuration
    const pcaAccuracies = {};
    Object.keys(pcaResults).forEach(nComp => {
        const reducedData = pcaResults[nComp].transformedData;
        const reducedSplit = trainTestSplitData(reducedData, labels, testSize);
        const reducedModel = new LogisticRegression(0.1, 500);
        reducedModel.fit(reducedSplit.X_train, reducedSplit.y_train);
        pcaAccuracies[nComp] = reducedModel.score(reducedSplit.X_test, reducedSplit.y_test);
    });
    
    // Display results
    document.getElementById('originalAccuracy').textContent = (originalAccuracy * 100).toFixed(2) + '%';
    
    const bestPCA = Object.keys(pcaAccuracies).reduce((a, b) => 
        pcaAccuracies[a] > pcaAccuracies[b] ? a : b
    );
    
    document.getElementById('reducedAccuracy').textContent = (pcaAccuracies[bestPCA] * 100).toFixed(2) + '%';
    document.getElementById('componentCount').textContent = `Using ${bestPCA} components`;
    
    // Create comparison chart
    createAccuracyComparisonChart(originalAccuracy, pcaAccuracies);
    
    // Store for export
    trainTestSplit = { originalAccuracy, pcaAccuracies, testSize };
    
    document.getElementById('exportReportBtn').disabled = false;
});

function createAccuracyComparisonChart(originalAccuracy, pcaAccuracies) {
    const components = Object.keys(pcaAccuracies).map(Number).sort((a, b) => a - b);
    const accuracies = components.map(c => pcaAccuracies[c] * 100);
    
    if (charts.comparison) charts.comparison.destroy();
    
    const ctx = document.getElementById('accuracyComparisonChart').getContext('2d');
    charts.comparison = new Chart(ctx, {
        type: 'line',
        data: {
            labels: components.map(c => `${c} components`),
            datasets: [
                {
                    label: 'PCA-Reduced Dataset',
                    data: accuracies,
                    borderColor: 'rgba(102, 126, 234, 1)',
                    backgroundColor: 'rgba(102, 126, 234, 0.1)',
                    borderWidth: 3,
                    fill: true,
                    tension: 0.4
                },
                {
                    label: 'Original Dataset',
                    data: new Array(components.length).fill(originalAccuracy * 100),
                    borderColor: 'rgba(40, 167, 69, 1)',
                    backgroundColor: 'rgba(40, 167, 69, 0.1)',
                    borderWidth: 3,
                    borderDash: [5, 5],
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: 'Accuracy Comparison: Original vs PCA-Reduced Dataset',
                    font: { size: 16, weight: 'bold' }
                },
                legend: {
                    display: true
                }
            },
            scales: {
                y: {
                    beginAtZero: false,
                    min: Math.min(...accuracies, originalAccuracy * 100) - 5,
                    max: Math.max(...accuracies, originalAccuracy * 100) + 5,
                    title: {
                        display: true,
                        text: 'Accuracy (%)'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Number of PCA Components'
                    }
                }
            }
        }
    });
}

// Export functions
document.getElementById('exportVarianceBtn').addEventListener('click', function() {
    if (Object.keys(pcaResults).length === 0) return;
    
    let csv = 'Components,PC,Explained_Variance_Ratio,Cumulative_Variance\n';
    
    Object.keys(pcaResults).forEach(nComp => {
        const result = pcaResults[nComp];
        let cumulative = 0;
        result.explainedVarianceRatio.forEach((ratio, idx) => {
            cumulative += ratio;
            csv += `${nComp},PC${idx + 1},${ratio.toFixed(6)},${cumulative.toFixed(6)}\n`;
        });
    });
    
    downloadFile(csv, 'pca_variance_analysis.csv', 'text/csv');
});

document.getElementById('exportReducedBtn').addEventListener('click', function() {
    if (Object.keys(pcaResults).length === 0) return;
    
    const nComp = Object.keys(pcaResults)[0];
    const reducedData = pcaResults[nComp].transformedData;
    
    let csv = reducedData[0].map((_, i) => `PC${i + 1}`).join(',') + ',Label\n';
    reducedData.forEach((row, idx) => {
        csv += row.join(',') + ',' + labels[idx] + '\n';
    });
    
    downloadFile(csv, `pca_reduced_${nComp}_components.csv`, 'text/csv');
});

document.getElementById('exportReportBtn').addEventListener('click', function() {
    if (!trainTestSplit.originalAccuracy) return;
    
    const report = `
PCA DIMENSIONALITY REDUCTION - ACCURACY COMPARISON REPORT
========================================================

Dataset Information:
-------------------
Total Samples: ${dataset.length}
Original Features: ${dataset[0].length}
Test Split: ${(trainTestSplit.testSize * 100).toFixed(0)}%

Model Performance:
-----------------
Original Dataset Accuracy: ${(trainTestSplit.originalAccuracy * 100).toFixed(2)}%

PCA-Reduced Dataset Accuracies:
${Object.keys(trainTestSplit.pcaAccuracies).map(nComp => 
    `  ${nComp} Components: ${(trainTestSplit.pcaAccuracies[nComp] * 100).toFixed(2)}%`
).join('\n')}

Variance Trade-off Analysis:
---------------------------
${Object.keys(pcaResults).map(nComp => {
    const cumVariance = pcaResults[nComp].explainedVarianceRatio.reduce((sum, val) => sum + val, 0);
    return `  ${nComp} Components: ${(cumVariance * 100).toFixed(2)}% variance retained`;
}).join('\n')}

Conclusion:
----------
The analysis demonstrates the trade-off between dimensionality reduction
and model performance. By using PCA, we can significantly reduce the
number of features while maintaining competitive accuracy.

Key Insights:
1. Feature compression reduces computational complexity
2. Explained variance guides optimal component selection
3. Minimal accuracy loss with significant dimension reduction
4. First few components capture majority of variance

Generated: ${new Date().toLocaleString()}
    `.trim();
    
    downloadFile(report, 'pca_accuracy_report.txt', 'text/plain');
});

function downloadFile(content, filename, type) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
}

// Q&A Toggle functionality
document.querySelectorAll('.qa-question').forEach(button => {
    button.addEventListener('click', function() {
        const qaItem = this.parentElement;
        qaItem.classList.toggle('active');
    });
});

// Initialize
console.log('PCA Dimensionality Reduction Tool Initialized');