// ==================== CONFIGURATION ====================
const API_BASE_URL = 'http://localhost:5001/api';

// ==================== STATE MANAGEMENT ====================
let currentFileId = null;
let currentSessionId = null;
let currentFeatures = [];
let uploadedFileName = '';

// ==================== DOM ELEMENTS ====================
const elements = {
    // Upload section
    uploadZone: document.getElementById('uploadZone'),
    fileInput: document.getElementById('fileInput'),
    fileInfo: document.getElementById('fileInfo'),
    fileName: document.getElementById('fileName'),
    fileRows: document.getElementById('fileRows'),
    fileColumns: document.getElementById('fileColumns'),
    viewPreviewBtn: document.getElementById('viewPreviewBtn'),
    dataPreview: document.getElementById('dataPreview'),

    // Config section
    configSection: document.getElementById('configSection'),
    targetColumn: document.getElementById('targetColumn'),
    modelType: document.getElementById('modelType'),
    scalerType: document.getElementById('scalerType'),
    modelName: document.getElementById('modelName'),
    trainBtn: document.getElementById('trainBtn'),

    // Progress section
    progressSection: document.getElementById('progressSection'),
    progressFill: document.getElementById('progressFill'),
    progressText: document.getElementById('progressText'),
    progressStatus: document.getElementById('progressStatus'),

    // Results section
    resultsSection: document.getElementById('resultsSection'),
    metricAccuracy: document.getElementById('metricAccuracy'),
    metricPrecision: document.getElementById('metricPrecision'),
    metricRecall: document.getElementById('metricRecall'),
    metricF1: document.getElementById('metricF1'),

    // Prediction section
    predictionSection: document.getElementById('predictionSection'),
    predictionForm: document.getElementById('predictionForm'),
    predictBtn: document.getElementById('predictBtn'),
    predictionResult: document.getElementById('predictionResult')
};

// ==================== FILE UPLOAD ====================

// Drag and drop handlers
elements.uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.add('drag-over');
});

elements.uploadZone.addEventListener('dragleave', () => {
    elements.uploadZone.classList.remove('drag-over');
});

elements.uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadZone.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileUpload(files[0]);
    }
});

// Click to browse
elements.uploadZone.addEventListener('click', (e) => {
    // Prevent double triggering if clicking the label or the input itself
    if (e.target.tagName !== 'LABEL' && e.target !== elements.fileInput) {
        elements.fileInput.click();
    }
});

elements.fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
        // Reset input so the same file can be selected again if needed
        elements.fileInput.value = '';
    }
});

// File upload handler
async function handleFileUpload(file) {
    if (!file.name.endsWith('.csv')) {
        alert('❌ Please upload a CSV file');
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        alert('❌ File size must be less than 10MB');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
        showLoading('Uploading file...');

        const response = await fetch(`${API_BASE_URL}/upload`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Upload failed');
        }

        hideLoading();

        // Store file info
        currentFileId = data.file_id;
        uploadedFileName = data.filename;
        currentFeatures = data.column_names;

        // Update UI
        elements.fileName.textContent = data.filename;
        elements.fileRows.textContent = data.rows.toLocaleString();
        elements.fileColumns.textContent = data.columns;

        elements.fileInfo.classList.remove('hidden');

        // Automatically show preview
        const table = createPreviewTable(data.preview);
        const previewTableDiv = document.getElementById('previewTable');
        previewTableDiv.innerHTML = '';
        previewTableDiv.appendChild(table);
        elements.dataPreview.classList.remove('hidden');

        // Populate target column dropdown
        elements.targetColumn.innerHTML = '<option value="">-- Select Target Column --</option>';
        data.column_names.forEach(col => {
            const option = document.createElement('option');
            option.value = col;
            option.textContent = col;
            elements.targetColumn.appendChild(option);
        });

        // Show preprocessing section
        document.getElementById('preprocessSection').classList.remove('hidden');

        // Store preview data for later
        window.previewData = data.preview;
        window.isPreprocessed = false;

    } catch (error) {
        hideLoading();
        alert(`❌ Error: ${error.message}`);
    }
}

// ==================== DATA PREPROCESSING ====================

const preprocessBtn = document.getElementById('preprocessBtn');
preprocessBtn.addEventListener('click', async () => {
    if (!currentFileId) {
        alert('❌ Please upload a file first');
        return;
    }

    if (window.isPreprocessed) {
        alert('ℹ️ Data is already preprocessed!');
        return;
    }

    try {
        // Show loading feedback
        preprocessBtn.disabled = true;
        preprocessBtn.innerHTML = '⏳ Preprocessing...';

        // Call real preprocessing API
        const targetColumn = elements.targetColumn.value; // Optional: pass target if selected

        const response = await fetch(`${API_BASE_URL}/preprocess`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                file_id: currentFileId,
                target_column: targetColumn
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Preprocessing failed');
        }

        const analysisData = await response.json();

        // Generate preprocessing report with real data
        generatePreprocessingReport(analysisData);

        // Mark as preprocessed
        window.isPreprocessed = true;

        // Show success message
        document.getElementById('preprocessStatus').classList.remove('hidden');

        // Update button
        preprocessBtn.innerHTML = '✅ Preprocessed';

        // Show config section
        document.getElementById('configSection').classList.remove('hidden');

        // Scroll to report
        document.getElementById('preprocessReport').scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    } catch (error) {
        preprocessBtn.disabled = false;
        preprocessBtn.innerHTML = '🔧 Preprocess Data';
        alert(`❌ Error: ${error.message}`);
    }
});

function generatePreprocessingReport(data) {
    const reportDiv = document.getElementById('preprocessReport');
    reportDiv.classList.remove('hidden');

    // Update statistics from real backend data
    document.getElementById('missingFixed').textContent = data.missing_fixed;
    document.getElementById('categoricalEncoded').textContent = data.initial_stats.categorical_cols.length;
    document.getElementById('numericalScaled').textContent = data.initial_stats.numerical_cols.length;
    document.getElementById('finalFeatures').textContent = data.final_stats.final_features;

    // Show original data (first 3 rows)
    const originalTable = createMiniTable(data.original_head.slice(0, 3));
    document.getElementById('originalDataPreview').innerHTML = '';
    document.getElementById('originalDataPreview').appendChild(originalTable);

    // Show processed data (first 3 rows)
    const processedTable = createMiniTable(data.processed_head.slice(0, 3));
    document.getElementById('processedDataPreview').innerHTML = '';
    document.getElementById('processedDataPreview').appendChild(processedTable);

    // Generate detailed steps from backend log
    let stepsHtml = '<div style="display: flex; flex-direction: column; gap: 12px;">';

    data.steps_log.forEach((step, index) => {
        const colors = ['#00d9ff', '#b644ff', '#39ff14', '#ffbe0b'];
        const color = colors[index % colors.length];

        stepsHtml += `
            <div style="padding: 12px; background: rgba(0, 0, 0, 0.2); border-left: 3px solid ${color}; border-radius: 6px;">
                <strong style="color: ${color};">Step ${index + 1}: ${step.step}</strong>
                <p style="margin: 8px 0 0 0; color: var(--text-secondary); font-size: 0.9rem;">
                    • <strong>Action:</strong> ${step.action}<br>
                    • <strong>Details:</strong> ${step.details}<br>
                    • <strong>Reasoning:</strong> <em>${step.reasoning}</em>
                </p>
            </div>
        `;
    });

    stepsHtml += '</div>';
    document.getElementById('stepsList').innerHTML = stepsHtml;
}

function createMiniTable(data) {
    const table = document.createElement('table');
    table.style.cssText = 'width: 100%; border-collapse: collapse; font-size: 0.85rem;';

    if (data.length === 0) return table;

    // Header
    const thead = document.createElement('thead');
    const headerRow = document.createElement('tr');
    Object.keys(data[0]).slice(0, 5).forEach(key => { // Show max 5 columns
        const th = document.createElement('th');
        th.textContent = key;
        th.style.cssText = 'padding: 8px; text-align: left; border-bottom: 2px solid rgba(0, 217, 255, 0.3); color: #00d9ff;';
        headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    // Body
    const tbody = document.createElement('tbody');
    data.forEach(row => {
        const tr = document.createElement('tr');
        Object.values(row).slice(0, 5).forEach(value => {
            const td = document.createElement('td');
            td.textContent = value !== null ? value : 'N/A';
            td.style.cssText = 'padding: 8px; border-bottom: 1px solid rgba(255, 255, 255, 0.1); color: var(--text-primary);';
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    return table;
}

function createPreviewTable(data) {
    const table = document.createElement('table');

    if (data.length === 0) return table;

    // Header
    const thead = document.createElement('thead');
    const headerRow = document.createElement('tr');
    Object.keys(data[0]).forEach(key => {
        const th = document.createElement('th');
        th.textContent = key;
        headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    // Body
    const tbody = document.createElement('tbody');
    data.forEach(row => {
        const tr = document.createElement('tr');
        Object.values(row).forEach(value => {
            const td = document.createElement('td');
            td.textContent = value !== null ? value : 'N/A';
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    return table;
}

// ==================== MODEL TRAINING ====================

elements.trainBtn.addEventListener('click', async () => {
    const targetColumn = elements.targetColumn.value;
    const modelType = elements.modelType.value;
    const scalerType = elements.scalerType.value;
    const modelName = elements.modelName.value.trim();

    // Validation
    if (!window.isPreprocessed) {
        alert('❌ Please preprocess the data first');
        document.getElementById('preprocessSection').scrollIntoView({ behavior: 'smooth' });
        return;
    }

    if (!targetColumn) {
        alert('❌ Please select a target column');
        return;
    }

    if (!modelName) {
        alert('❌ Please enter a model name');
        return;
    }

    // Show progress section
    elements.progressSection.classList.remove('hidden');
    elements.resultsSection.classList.add('hidden');
    elements.predictionSection.classList.add('hidden');

    // Reset progress
    updateProgress(0, 'Starting training...');

    try {
        const response = await fetch(`${API_BASE_URL}/train`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                file_id: currentFileId,
                target_column: targetColumn,
                model_type: modelType,
                scaler_type: scalerType,
                model_name: modelName
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Training failed');
        }

        // Simulate progress (since we're not using SSE for simplicity)
        await simulateTrainingProgress();

        // Store session info
        currentSessionId = data.session_id;
        currentFeatures = data.feature_names;

        // Show results
        displayResults(data);

        // Generate prediction form
        generatePredictionForm(data.feature_names);

    } catch (error) {
        elements.progressSection.classList.add('hidden');
        alert(`❌ Training Error: ${error.message}`);
    }
});

async function simulateTrainingProgress() {
    const steps = [
        { progress: 10, text: 'Preprocessing data...' },
        { progress: 30, text: 'Data preprocessing complete' },
        { progress: 40, text: 'Initializing model...' },
        { progress: 60, text: 'Training model...' },
        { progress: 85, text: 'Calculating metrics...' },
        { progress: 95, text: 'Generating visualizations...' },
        { progress: 100, text: 'Training complete!' }
    ];

    for (const step of steps) {
        updateProgress(step.progress, step.text);
        await sleep(500);
    }
}

function updateProgress(percent, status) {
    elements.progressFill.style.width = `${percent}%`;
    elements.progressText.textContent = `${percent}%`;
    elements.progressStatus.textContent = status;
}

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// ==================== DISPLAY RESULTS ====================

function displayResults(data) {
    // Hide progress, show results
    elements.progressSection.classList.add('hidden');
    elements.resultsSection.classList.remove('hidden');
    elements.predictionSection.classList.remove('hidden');

    // Check task type (classification vs regression)
    const taskType = data.task_type || 'classification';

    if (taskType === 'classification') {
        // Display classification metrics
        elements.metricAccuracy.textContent = (data.metrics.accuracy * 100).toFixed(1) + '%';
        elements.metricPrecision.textContent = (data.metrics.precision * 100).toFixed(1) + '%';
        elements.metricRecall.textContent = (data.metrics.recall * 100).toFixed(1) + '%';
        elements.metricF1.textContent = (data.metrics.f1_score * 100).toFixed(1) + '%';

        // Render classification charts
        if (data.visualizations.confusion_matrix) {
            renderConfusionMatrix(data.visualizations.confusion_matrix);
        }

        if (data.visualizations.roc_curve) {
            renderROCCurve(data.visualizations.roc_curve);
        } else {
            document.getElementById('rocContainer').classList.add('hidden');
        }
    } else {
        // Display regression metrics
        // Update metric labels and values for regression
        document.querySelector('#metricAccuracy').parentElement.querySelector('.metric-label').textContent = 'R² SCORE';
        document.querySelector('#metricPrecision').parentElement.querySelector('.metric-label').textContent = 'RMSE';
        document.querySelector('#metricRecall').parentElement.querySelector('.metric-label').textContent = 'MAE';
        document.querySelector('#metricF1').parentElement.querySelector('.metric-label').textContent = 'MSE';

        elements.metricAccuracy.textContent = data.metrics.r2_score.toFixed(3);
        elements.metricPrecision.textContent = data.metrics.rmse.toFixed(2);
        elements.metricRecall.textContent = data.metrics.mae.toFixed(2);
        elements.metricF1.textContent = data.metrics.mse.toFixed(2);

        // Render regression charts
        if (data.visualizations.predictions_plot) {
            renderPredictionsPlot(data.visualizations.predictions_plot);
        }

        if (data.visualizations.residuals_plot) {
            renderResidualsPlot(data.visualizations.residuals_plot);
        }
    }

    // Feature importance (common to both)
    if (data.visualizations.feature_importance) {
        renderFeatureImportance(data.visualizations.feature_importance);
    } else {
        document.getElementById('featureContainer').classList.add('hidden');
    }

    // Scroll to results
    elements.resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// ==================== CHART RENDERING ====================

function renderConfusionMatrix(data) {
    const container = document.getElementById('confusionMatrixChart').parentElement;

    // Recreate canvas to avoid destroy issues
    container.innerHTML = '<canvas id="confusionMatrixChart"></canvas>';
    const ctx = document.getElementById('confusionMatrixChart').getContext('2d');

    const matrix = data.matrix;
    const labels = data.labels;

    window.confusionChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['True Negative', 'False Positive', 'False Negative', 'True Positive'],
            datasets: [{
                label: 'Count',
                data: [matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]],
                backgroundColor: [
                    'rgba(0, 217, 255, 0.7)',
                    'rgba(255, 0, 110, 0.7)',
                    'rgba(255, 190, 11, 0.7)',
                    'rgba(57, 255, 20, 0.7)'
                ],
                borderColor: [
                    '#00d9ff',
                    '#ff006e',
                    '#ffbe0b',
                    '#39ff14'
                ],
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#00d9ff',
                    bodyColor: '#e2e8f0'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                },
                x: {
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                }
            }
        }
    });
}

function renderROCCurve(data) {
    const container = document.getElementById('rocChart').parentElement;

    // Recreate canvas to avoid destroy issues
    container.innerHTML = '<canvas id="rocChart"></canvas>';
    const ctx = document.getElementById('rocChart').getContext('2d');

    window.rocChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: data.fpr,
            datasets: [{
                label: `ROC Curve (AUC = ${data.auc.toFixed(3)})`,
                data: data.tpr,
                borderColor: '#00d9ff',
                backgroundColor: 'rgba(0, 217, 255, 0.1)',
                borderWidth: 3,
                fill: true,
                tension: 0.4,
                pointRadius: 0
            }, {
                label: 'Random Classifier',
                data: data.fpr.map(x => x),
                borderColor: '#ff006e',
                borderWidth: 2,
                borderDash: [5, 5],
                pointRadius: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    labels: {
                        color: '#a0aec0'
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#00d9ff',
                    bodyColor: '#e2e8f0'
                }
            },
            scales: {
                y: {
                    title: {
                        display: true,
                        text: 'True Positive Rate',
                        color: '#00d9ff'
                    },
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'False Positive Rate',
                        color: '#00d9ff'
                    },
                    type: 'linear',
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                }
            }
        }
    });
}

function renderFeatureImportance(data) {
    const container = document.getElementById('featureChart').parentElement;

    // Recreate canvas to avoid destroy issues
    container.innerHTML = '<canvas id="featureChart"></canvas>';
    const ctx = document.getElementById('featureChart').getContext('2d');

    window.featureChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.features,
            datasets: [{
                label: 'Importance',
                data: data.importance,
                backgroundColor: 'rgba(182, 68, 255, 0.7)',
                borderColor: '#b644ff',
                borderWidth: 2
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#00d9ff',
                    bodyColor: '#e2e8f0'
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                },
                y: {
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                }
            }
        }
    });
}

function renderPredictionsPlot(data) {
    const container = document.getElementById('confusionMatrixChart').parentElement;

    // Recreate canvas
    container.innerHTML = '<canvas id="confusionMatrixChart"></canvas>';
    const ctx = document.getElementById('confusionMatrixChart').getContext('2d');

    window.confusionChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [{
                label: 'Predictions',
                data: data.actual.map((actual, i) => ({ x: actual, y: data.predicted[i] })),
                backgroundColor: 'rgba(0, 217, 255, 0.6)',
                borderColor: '#00d9ff',
                borderWidth: 1
            }, {
                label: 'Perfect Prediction',
                data: data.actual.map(val => ({ x: val, y: val })),
                type: 'line',
                borderColor: '#39ff14',
                borderWidth: 2,
                borderDash: [5, 5],
                pointRadius: 0,
                fill: false
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    labels: {
                        color: '#a0aec0'
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#00d9ff',
                    bodyColor: '#e2e8f0'
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Actual Values',
                        color: '#00d9ff'
                    },
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Predicted Values',
                        color: '#00d9ff'
                    },
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                }
            }
        }
    });
}

function renderResidualsPlot(data) {
    const container = document.getElementById('rocChart').parentElement;

    // Recreate canvas
    container.innerHTML = '<canvas id="rocChart"></canvas>';
    const ctx = document.getElementById('rocChart').getContext('2d');

    window.rocChart = new Chart(ctx, {
        type: 'scatter',
        data: {
            datasets: [{
                label: 'Residuals',
                data: data.predicted.map((pred, i) => ({ x: pred, y: data.residuals[i] })),
                backgroundColor: 'rgba(182, 68, 255, 0.6)',
                borderColor: '#b644ff',
                borderWidth: 1
            }, {
                label: 'Zero Line',
                data: data.predicted.map(val => ({ x: val, y: 0 })),
                type: 'line',
                borderColor: '#39ff14',
                borderWidth: 2,
                borderDash: [5, 5],
                pointRadius: 0,
                fill: false
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    labels: {
                        color: '#a0aec0'
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    titleColor: '#00d9ff',
                    bodyColor: '#e2e8f0'
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: 'Predicted Values',
                        color: '#00d9ff'
                    },
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: 'Residuals',
                        color: '#00d9ff'
                    },
                    grid: {
                        color: 'rgba(0, 217, 255, 0.1)'
                    },
                    ticks: {
                        color: '#a0aec0'
                    }
                }
            }
        }
    });
}

// ==================== PREDICTION ====================

function generatePredictionForm(features) {
    elements.predictionForm.innerHTML = '';

    features.forEach(feature => {
        const formGroup = document.createElement('div');
        formGroup.className = 'form-group';

        const label = document.createElement('label');
        label.textContent = feature;
        label.htmlFor = `pred_${feature}`;

        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.id = `pred_${feature}`;
        input.name = feature;
        input.className = 'form-input';
        input.placeholder = `Enter ${feature}`;
        input.required = true;

        formGroup.appendChild(label);
        formGroup.appendChild(input);
        elements.predictionForm.appendChild(formGroup);
    });
}

elements.predictBtn.addEventListener('click', async () => {
    if (!currentSessionId) {
        alert('❌ Please train a model first');
        return;
    }

    // Collect input data
    const inputData = {};
    const inputs = elements.predictionForm.querySelectorAll('input');

    for (const input of inputs) {
        if (!input.value) {
            alert(`❌ Please fill in all fields`);
            return;
        }
        inputData[input.name] = parseFloat(input.value);
    }

    try {
        showLoading('Making prediction...');

        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                session_id: currentSessionId,
                input_data: inputData
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Prediction failed');
        }

        hideLoading();

        // Display result
        displayPredictionResult(data);

    } catch (error) {
        hideLoading();
        alert(`❌ Prediction Error: ${error.message}`);
    }
});

function displayPredictionResult(data) {
    let html = `
        <h3>🎯 Prediction Result</h3>
        <div class="result-value">${data.prediction === 0 ? 'Negative (0)' : 'Positive (1)'}</div>
    `;

    if (data.probability) {
        html += `
            <div class="probability">
                <div class="probability-item">
                    <div class="label">Negative Probability</div>
                    <div class="value">${(data.probability.negative * 100).toFixed(1)}%</div>
                </div>
                <div class="probability-item">
                    <div class="label">Positive Probability</div>
                    <div class="value">${(data.probability.positive * 100).toFixed(1)}%</div>
                </div>
            </div>
        `;
    }

    elements.predictionResult.innerHTML = html;
    elements.predictionResult.classList.remove('hidden');

    // Scroll to result
    elements.predictionResult.scrollIntoView({ behavior: 'smooth' });
}

// ==================== UTILITY FUNCTIONS ====================

function showLoading(message) {
    // Simple loading implementation - you can enhance this
    console.log('Loading:', message);
}

function hideLoading() {
    console.log('Loading complete');
}

// ==================== INITIALIZATION ====================

console.log('🚀 ML Training Studio initialized');
console.log('📍 Ready to upload CSV files and train models!');
