async function runAnalysis() {
    const textInput = document.getElementById('analyzerInput').value.trim();
    if (!textInput) return;

    const btn = document.getElementById('analyzeBtn');
    const loader = document.getElementById('loader');
    const resultsArea = document.getElementById('resultsArea');
    
    btn.disabled = true;
    loader.style.display = 'block';
    resultsArea.style.opacity = '0.5';

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: textInput })
        });

        const data = await response.json();
        
        if (response.ok) {
            resultsArea.style.display = 'grid';
            setTimeout(() => resultsArea.style.opacity = '1', 50);

            // Populate Section 1: Encoding
            const tokenList = data.tokens.join(', ');
            document.getElementById('latentMap').innerHTML = `<span style="color:white">Tokens:</span> [${tokenList}]<br><span style="color:var(--text-muted)">Projecting ${data.tokens.length} semantic vectors into 2-qubit Hilbert space.</span>`;
            
            // Populate Section 2: Sentiment Gravity
            const avgProb = (data.probabilities.positive * 100).toFixed(0);
            document.getElementById('wordDensity').innerHTML = `<span style="color:white">Observed Bias:</span> ${avgProb}% Positive<br><span style="color:var(--text-muted)">Calculating individual word influence on circuit rotations.</span>`;
            
            // Populate Section 5: Quantum Correlation (Math)
            const coherence = (data.quantum_coherence).toFixed(4);
            const alpha = Math.sqrt(data.probabilities.positive).toFixed(3);
            const beta = Math.sqrt(data.probabilities.negative).toFixed(3);
            document.getElementById('quantumMath').innerHTML = `
                <div style="font-size:0.85rem; line-height:1.4;">
                    <span style="color:#60a5fa">|ψ⟩ = ${alpha}|1⟩ + ${beta}i|0⟩</span><br>
                    <span style="color:var(--text-muted)">Tr(ρ) = 1.000</span><br>
                    <span style="color:var(--text-muted)">Coherence: ${coherence}</span><br>
                    <span style="color:#fb7185">⟨σz⟩ = ${(data.probabilities.positive - data.probabilities.negative).toFixed(3)}</span>
                </div>`;

            // Populate Section 3: Interference
            const dm = data.final_density_matrix;
            const purity = (data.quantum_coherence).toFixed(3);
            document.getElementById('sentenceDensity').innerHTML = `<span style="color:white">State Purity:</span> ${purity}<br><span style="color:var(--text-muted)">Measuring the 'mixedness' of the sentence's quantum signature.</span>`;

            // Populate Section 4
            const pos = (data.probabilities.positive * 100).toFixed(1);
            const neg = (data.probabilities.negative * 100).toFixed(1);

            document.getElementById('posProb').innerText = `${pos}%`;
            document.getElementById('posBar').style.width = `${pos}%`;
            
            document.getElementById('negProb').innerText = `${neg}%`;
            document.getElementById('negBar').style.width = `${neg}%`;

            const verdict = document.getElementById('finalVerdict');
            const sarcasmBadge = document.getElementById('sarcasmBadge');
            
            if (pos >= 50) {
                verdict.innerHTML = `<span class="badge positive">Measured: POSITIVE</span>`;
            } else {
                verdict.innerHTML = `<span class="badge negative">Measured: NEGATIVE</span>`;
            }

            // Sarcasm Handling
            if (data.is_sarcastic) {
                sarcasmBadge.style.display = 'block';
            } else {
                sarcasmBadge.style.display = 'none';
            }

        } else {
            alert("Convergence Failed: " + data.detail);
        }
    } catch (err) {
        console.error(err);
        alert("Quantum Interface Error: Could not connect to the backend.");
    } finally {
        btn.disabled = false;
        loader.style.display = 'none';
        resultsArea.style.opacity = '1';
    }
}

// Add enter key listener
document.getElementById('analyzerInput').addEventListener('keypress', function(e) {
    if(e.key === 'Enter') runAnalysis();
});
