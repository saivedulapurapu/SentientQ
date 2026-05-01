async function loadReputationData() {
    const table = document.getElementById('reputationTable');
    const tbody = document.getElementById('tableBody');
    const loader = document.getElementById('loader');
    
    // Reset UI
    table.style.opacity = '0';
    setTimeout(() => table.style.display = 'none', 300);
    loader.style.display = 'block';
    tbody.innerHTML = '';

    try {
        const response = await fetch('/api/reputation');
        const data = await response.json();
        
        if (response.ok) {
            data.forEach(brand => {
                const tr = document.createElement('tr');
                
                const posStr = (brand.sentiment.positive * 100).toFixed(1) + '%';
                const negStr = (brand.sentiment.negative * 100).toFixed(1) + '%';
                const stabilityStr = brand.stability.toFixed(3);
                
                // Determine Verdict
                let verdictHTML = "";
                if (brand.stability > 0.8) verdictHTML = '<span class="badge positive" style="box-shadow: 0 0 10px rgba(16,185,129,0.5)">Highly Stable</span>';
                else if (brand.stability > 0.6) verdictHTML = '<span class="badge" style="background:rgba(245,158,11,0.2); color:#f59e0b; border: 1px solid rgba(245,158,11,0.5);">Moderate</span>';
                else verdictHTML = '<span class="badge negative">Chaotic / Divided</span>';

                tr.innerHTML = `
                    <td style="font-weight: 600; color: white;">${brand.brand}</td>
                    <td style="color: var(--text-muted);">${brand.review_count} Reviews</td>
                    <td style="color: var(--quantum-green); font-weight:600;">${posStr}</td>
                    <td style="color: var(--quantum-red); font-weight:600;">${negStr}</td>
                    <td style="font-family: monospace; color: #a78bfa;">${stabilityStr}</td>
                    <td>${verdictHTML}</td>
                `;
                tbody.appendChild(tr);
            });

            loader.style.display = 'none';
            table.style.display = 'table';
            setTimeout(() => table.style.opacity = '1', 50);

        } else {
            alert("Error loading data: " + data.detail);
        }
    } catch(err) {
        console.error(err);
        alert("Failed to connect to backend telemetry.");
    } finally {
        loader.style.display = 'none';
    }
}

// Auto load on start
window.addEventListener('DOMContentLoaded', loadReputationData);
