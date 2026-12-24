document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('upload-file');
    const input = document.getElementById('imageUpload');
    const button = document.getElementById('btn-predict');
    const result = document.getElementById('result');
    const loader = document.querySelector('.loader');
    let busy = false;
    input.addEventListener('change', () => { result.textContent = ''; });
    form.addEventListener('submit', async (event) => {
        event.preventDefault();
        if (busy || !input.files.length) return;
        busy = true;
        button.disabled = true;
        input.disabled = true;
        loader.hidden = false;
        result.textContent = '';
        const body = new FormData();
        body.append('file', input.files[0]);
        try {
            const response = await fetch('/predict', {method: 'POST', body});
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Prediction failed.');
            result.textContent = 'Predicted digit: ' + data.digit;
        } catch (error) {
            result.textContent = error.message || 'Connection failed. Please retry.';
        } finally {
            busy = false;
            button.disabled = false;
            input.disabled = false;
            loader.hidden = true;
        }
    });
});
