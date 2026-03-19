// script.js — Brain Tumor Classifier Frontend

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const dropzoneContent = document.getElementById('dropzoneContent');
const previewContainer = document.getElementById('previewContainer');
const previewImage = document.getElementById('previewImage');
const removeBtn = document.getElementById('removeBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnText = document.querySelector('.btn-text');
const btnLoader = document.getElementById('btnLoader');
const uploadCard = document.getElementById('uploadCard');
const resultCard = document.getElementById('resultCard');
const resultClass = document.getElementById('resultClass');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceBar = document.getElementById('confidenceBar');
const resultDetails = document.getElementById('resultDetails');
const newScanBtn = document.getElementById('newScanBtn');
const errorToast = document.getElementById('errorToast');
const errorText = document.getElementById('errorText');

let selectedFile = null;

// ===== Tumor Info =====
const tumorInfo = {
    glioma: 'Glioma is a type of tumor that occurs in the brain and spinal cord, originating from glial cells.',
    meningioma: 'Meningioma is a tumor that arises from the meninges — the membranes surrounding the brain and spinal cord.',
    pituitary: 'Pituitary tumor is an abnormal growth in the pituitary gland, which controls hormone production.',
    no_tumor: 'No tumor detected. The scan appears normal based on the model\'s analysis.',
};

// ===== Dropzone Events =====
dropzone.addEventListener('click', () => fileInput.click());

dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
});

dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('drag-over');
});

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0) handleFile(files[0]);
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});

// ===== File Handling =====
function handleFile(file) {
    const validTypes = ['image/jpeg', 'image/png', 'image/bmp', 'image/tiff'];
    if (!validTypes.includes(file.type)) {
        showError('Please upload a valid image (JPEG, PNG, BMP, or TIFF).');
        return;
    }
    if (file.size > 10 * 1024 * 1024) {
        showError('File is too large. Maximum size is 10 MB.');
        return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        dropzoneContent.style.display = 'none';
        previewContainer.style.display = 'inline-block';
    };
    reader.readAsDataURL(file);

    analyzeBtn.disabled = false;

    // Hide result card if showing
    resultCard.style.display = 'none';
}

removeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUpload();
});

function resetUpload() {
    selectedFile = null;
    fileInput.value = '';
    previewContainer.style.display = 'none';
    dropzoneContent.style.display = 'block';
    analyzeBtn.disabled = true;
}

// ===== Analyze =====
analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // Loading state
    btnText.style.display = 'none';
    btnLoader.style.display = 'flex';
    analyzeBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append('file', selectedFile);

        const response = await fetch('/predict/', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || 'Prediction failed.');
        }

        showResult(data);
    } catch (err) {
        showError(err.message || 'Something went wrong. Please try again.');
    } finally {
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
        analyzeBtn.disabled = false;
    }
});

// ===== Show Result =====
function showResult(data) {
    const cls = data.predicted_class;
    const conf = data.confidence;

    resultClass.textContent = cls.replace('_', ' ');
    confidenceValue.textContent = conf.toFixed(1) + '%';

    // Animate confidence bar
    confidenceBar.style.width = '0%';
    requestAnimationFrame(() => {
        requestAnimationFrame(() => {
            confidenceBar.style.width = conf + '%';
        });
    });

    // Color confidence based on value
    if (conf >= 80) {
        confidenceBar.style.background = 'linear-gradient(90deg, var(--accent), var(--success))';
    } else if (conf >= 50) {
        confidenceBar.style.background = 'linear-gradient(90deg, var(--accent), var(--warning))';
    } else {
        confidenceBar.style.background = 'linear-gradient(90deg, var(--danger), var(--warning))';
    }

    // Details
    resultDetails.innerHTML = `
        <div class="detail-row">
            <span class="detail-label">Classification</span>
            <span class="detail-value">${cls.replace('_', ' ')}</span>
        </div>
        <div class="detail-row">
            <span class="detail-label">Confidence</span>
            <span class="detail-value">${conf.toFixed(2)}%</span>
        </div>
        <div class="detail-row">
            <span class="detail-label">File</span>
            <span class="detail-value">${data.filename || 'N/A'}</span>
        </div>
        <div style="margin-top: 8px; color: var(--text-muted); font-size: 0.8rem; line-height: 1.5;">
            ${tumorInfo[cls] || ''}
        </div>
    `;

    // Show result card
    resultCard.style.display = 'block';
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ===== New Scan =====
newScanBtn.addEventListener('click', () => {
    resultCard.style.display = 'none';
    resetUpload();
    uploadCard.scrollIntoView({ behavior: 'smooth' });
});

// ===== Error Toast =====
function showError(message) {
    errorText.textContent = message;
    errorToast.style.display = 'flex';
    setTimeout(() => {
        errorToast.style.display = 'none';
    }, 5000);
}
