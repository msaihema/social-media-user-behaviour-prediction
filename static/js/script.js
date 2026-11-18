/**
 * Social Media User Behaviour Prediction
 * Client-Side JavaScript Utilities
 */

document.addEventListener('DOMContentLoaded', () => {
    // 1. Auto-dismiss flash alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert-dismissible');
    alerts.forEach(alert => {
        setTimeout(() => {
            const bsAlert = bootstrap.Alert.getOrCreateInstance(alert);
            if (bsAlert) {
                bsAlert.close();
            }
        }, 5000);
    });

    // 2. Prediction Form Presets
    const presets = {
        'happy_creator': {
            platform: 'Instagram',
            gender: 'Female',
            age: 26,
            daily_usage_time: 155,
            posts_per_day: 5,
            likes_received: 95,
            comments_received: 32,
            messages_sent: 35
        },
        'neutral_browser': {
            platform: 'LinkedIn',
            gender: 'Male',
            age: 29,
            daily_usage_time: 65,
            posts_per_day: 1,
            likes_received: 12,
            comments_received: 4,
            messages_sent: 14
        },
        'anxious_scroller': {
            platform: 'Facebook',
            gender: 'Non-binary',
            age: 27,
            daily_usage_time: 110,
            posts_per_day: 3,
            likes_received: 35,
            comments_received: 15,
            messages_sent: 25
        },
        'reactive_debater': {
            platform: 'Twitter',
            gender: 'Male',
            age: 28,
            daily_usage_time: 90,
            posts_per_day: 4,
            likes_received: 28,
            comments_received: 22,
            messages_sent: 22
        }
    };

    window.applyPreset = function(presetKey) {
        const data = presets[presetKey];
        if (!data) return;

        const form = document.getElementById('predictionForm');
        if (!form) return;

        if (form.elements['platform']) form.elements['platform'].value = data.platform;
        if (form.elements['gender']) form.elements['gender'].value = data.gender;
        if (form.elements['age']) form.elements['age'].value = data.age;
        if (form.elements['daily_usage_time']) form.elements['daily_usage_time'].value = data.daily_usage_time;
        if (form.elements['posts_per_day']) form.elements['posts_per_day'].value = data.posts_per_day;
        if (form.elements['likes_received']) form.elements['likes_received'].value = data.likes_received;
        if (form.elements['comments_received']) form.elements['comments_received'].value = data.comments_received;
        if (form.elements['messages_sent']) form.elements['messages_sent'].value = data.messages_sent;

        // Visual feedback
        form.classList.add('border-primary');
        setTimeout(() => form.classList.remove('border-primary'), 600);
    };

    // 3. Client-side Form Validation
    const predictionForm = document.getElementById('predictionForm');
    if (predictionForm) {
        predictionForm.addEventListener('submit', (e) => {
            const age = parseFloat(predictionForm.elements['age'].value);
            const usage = parseFloat(predictionForm.elements['daily_usage_time'].value);

            if (isNaN(age) || age < 13 || age > 100) {
                e.preventDefault();
                alert('Please enter a realistic age between 13 and 100.');
                return false;
            }

            if (isNaN(usage) || usage < 1 || usage > 1440) {
                e.preventDefault();
                alert('Please enter a daily usage time between 1 and 1440 minutes.');
                return false;
            }

            const btn = document.getElementById('submitPredictBtn');
            if (btn) {
                btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing Behaviour...';
                btn.disabled = true;
                predictionForm.submit();
            }
        });
    }

    // 4. Password Confirmation Check
    const registerForm = document.getElementById('registerForm');
    if (registerForm) {
        registerForm.addEventListener('submit', (e) => {
            const pwd = registerForm.elements['password'].value;
            const confirmPwd = registerForm.elements['confirm_password'].value;

            if (pwd.length < 6) {
                e.preventDefault();
                alert('Password must be at least 6 characters long.');
                return false;
            }

            if (pwd !== confirmPwd) {
                e.preventDefault();
                alert('Passwords do not match. Please re-check.');
                return false;
            }
        });
    }
});
