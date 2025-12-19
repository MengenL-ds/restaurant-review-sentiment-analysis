async function analyze() {
    const text = document.getElementById('review').value.trim();
    if (!text) return alert('Please enter a review');
    
    const btn = document.getElementById('analyzeBtn');
    btn.textContent = 'Analyzing...';
    btn.disabled = true;
    
    try {
        const modelName = document.getElementById('modelSelect').value;
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({text, model_name: modelName})
        });
        
        const data = await response.json();
        
        document.getElementById('ratingValue').textContent = data.predicted_rating.toFixed(1) + ' stars';
        document.getElementById('modelUsed').textContent = data.model;
        document.getElementById('confidence').textContent = (data.confidence * 100).toFixed(1) + '%';
        
        const probBars = Object.entries(data.probabilities)
            .sort((a, b) => parseFloat(a[0]) - parseFloat(b[0]))
            .map(([rating, prob]) => `
                <div class="prob-bar">
                    <div class="prob-label">${rating} ★ - ${(prob * 100).toFixed(0)}%</div>
                    <div class="bar"><div class="bar-fill" style="width: ${prob * 100}%"></div></div>
                </div>
            `).join('');
        
        document.getElementById('probBars').innerHTML = probBars;
        document.getElementById('result').style.display = 'block';
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        btn.textContent = 'Analyze';
        btn.disabled = false;
    }
}

async function batchAnalyze() {
    const fileInput = document.getElementById('csvFile');
    const file = fileInput.files[0];
    
    if (!file) return alert('Please select a CSV file');
    
    const btn = document.getElementById('batchBtn');
    const status = document.getElementById('batchStatus');
    
    btn.textContent = 'Processing...';
    btn.disabled = true;
    status.textContent = 'Analyzing reviews...';
    
    try {
        const modelName = document.getElementById('modelSelect').value;
        const formData = new FormData();
        formData.append('file', file);
        formData.append('model_name', modelName);
        
        const response = await fetch('/batch-predict', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) throw new Error('Batch prediction failed');
        
        // Download the results CSV
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'predictions.csv';
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);
        
        status.textContent = 'Success! Results downloaded.';
        status.style.color = 'green';
    } catch (error) {
        status.textContent = 'Error: ' + error.message;
        status.style.color = 'red';
    } finally {
        btn.textContent = 'Analyze CSV';
        btn.disabled = false;
    }
}
