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

    // 2. Prediction Form Presets (Option 2: 3-Tier Activity Level)
    const presets = {
        'high_activity': {
            platform: 'Instagram',
            gender: 'Female',
            age: 24,
            posts_per_day: 6,
            likes_received: 85,
            comments_received: 25,
            messages_sent: 35
        },
        'moderate_activity': {
            platform: 'Twitter',
            gender: 'Male',
            age: 28,
            posts_per_day: 3,
            likes_received: 35,
            comments_received: 12,
            messages_sent: 20
        },
        'low_activity': {
            platform: 'LinkedIn',
            gender: 'Non-binary',
            age: 32,
            posts_per_day: 1,
            likes_received: 10,
            comments_received: 4,
            messages_sent: 10
        },
        'networker': {
            platform: 'Whatsapp',
            gender: 'Female',
            age: 26,
            posts_per_day: 4,
            likes_received: 55,
            comments_received: 18,
            messages_sent: 30
        },
        'passive_lurker': {
            platform: 'Instagram',
            gender: 'Female',
            age: 19,
            posts_per_day: 0,
            likes_received: 0,
            comments_received: 0,
            messages_sent: 0
        },
        'boundary_min': {
            platform: 'LinkedIn',
            gender: 'Female',
            age: 21,
            posts_per_day: 1,
            likes_received: 5,
            comments_received: 2,
            messages_sent: 8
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
            const posts = parseFloat(predictionForm.elements['posts_per_day'].value);
            const likes = parseFloat(predictionForm.elements['likes_received'].value);

            if (isNaN(age) || age < 13 || age > 100) {
                e.preventDefault();
                alert('Please enter a realistic age between 13 and 100.');
                return false;
            }

            if (isNaN(posts) || posts < 0 || posts > 100) {
                e.preventDefault();
                alert('Please enter posts per day between 0 and 100.');
                return false;
            }

            if (isNaN(likes) || likes < 0 || likes > 10000) {
                e.preventDefault();
                alert('Please enter likes received between 0 and 10000.');
                return false;
            }

            const btn = document.getElementById('submitPredictBtn');
            if (btn) {
                btn.disabled = true;
                btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analyzing Behaviour...';
            }
        });
    }

    // 4. Smooth scrolling for anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                e.preventDefault();
                target.scrollIntoView({
                    behavior: 'smooth'
                });
            }
        });
    });
});
