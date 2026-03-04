
// ── v25.7.0 locale-aware price formatter ──────────────────────────────────
function sfFmt(amount) {
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(amount);
  var sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return sym + Math.round(amount).toLocaleString();
}
function sfSym() { return (window.SFLocale && window.SFLocale.symbol) || '₱'; }
/** SEC: HTML-escape untrusted strings before innerHTML interpolation. */
function h(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
// ────────────────────────────────────────────────────────────────────────────
/* SwiftFix — swiftfix-premium.js  (H1: extracted from swiftfix-premium.html) */
        // ===== SERVICE DATA =====
        // pricingType: 'checkup' = requires diagnostic visit, 'fixed' = flat rate service
        // checkupFee: cost for diagnostic visit (deducted from final bill if approved)
        // basePrice: starting labor cost (materials extra)
        // Prices based on 2024-2025 Metro Manila market rates
        const servicesData = {
            home: [
                // Plumbing
                {icon:'build', name:'Plumbing Repair', price:'₱350', pricingType:'checkup', checkupFee:350, desc:'Leak fixes, pipe repairs, drain issues. Technician inspects and provides quote on-site.', note:'Check-up fee deducted from final bill'},
                {icon:'build', name:'Plumbing Install', price:'₱500', pricingType:'fixed', basePrice:500, desc:'Faucet, toilet, bidet installation. Fixed labor rate + materials.', note:'Materials charged separately'},
                {icon:'shower', name:'Water Heater Install', price:'₱800', pricingType:'fixed', basePrice:800, desc:'Electric or gas water heater installation. All brands.', note:'Unit not included'},
                {icon:'plumbing', name:'Septic Tank Cleaning', price:'₱2,500', pricingType:'fixed', basePrice:2500, desc:'Full septic tank pump-out and cleaning service.', note:'Standard tank size'},
                // Electrical
                {icon:'bolt', name:'Electrical Repair', price:'₱400', pricingType:'checkup', checkupFee:400, desc:'Breaker issues, outlet problems, wiring repairs. Requires on-site diagnosis.', note:'Check-up fee deducted from final bill'},
                {icon:'bolt', name:'Electrical Install', price:'₱450', pricingType:'fixed', basePrice:450, desc:'Outlet, switch, lighting installation. Fixed labor rate.', note:'Materials charged separately'},
                {icon:'lightbulb', name:'Ceiling Fan Install', price:'₱350', pricingType:'fixed', basePrice:350, desc:'Ceiling fan installation with wiring. All brands.', note:'Fan unit not included'},
                {icon:'power', name:'Appliance Repair', price:'₱400', pricingType:'checkup', checkupFee:400, desc:'Ref, washing machine, oven repairs. Requires diagnosis.', note:'Check-up fee deducted from final bill'},
                // Cleaning
                {icon:'cleaning_services', name:'Basic Cleaning', price:'₱550', pricingType:'fixed', basePrice:550, desc:'2-3 hour condo/apartment cleaning. Sweeping, mopping, bathroom, kitchen.', note:'For units up to 50sqm'},
                {icon:'cleaning_services', name:'Deep Cleaning', price:'₱1,200', pricingType:'fixed', basePrice:1200, desc:'Thorough cleaning including cabinets, appliances, scrubbing. 4-5 hours.', note:'Add ₱300 for homes >50sqm'},
                {icon:'roofing', name:'Post-Construction', price:'₱2,000', pricingType:'fixed', basePrice:2000, desc:'Heavy-duty cleaning after renovation or construction.', note:'Price varies by area'},
                {icon:'weekend', name:'Sofa/Mattress Clean', price:'₱600', pricingType:'fixed', basePrice:600, desc:'Deep vacuum and shampoo for sofa or mattress.', note:'Per piece, large items +₱200'},
                // Aircon
                {icon:'ac_unit', name:'Aircon Cleaning', price:'₱500', pricingType:'fixed', basePrice:500, desc:'Split-type AC cleaning per unit. Filter wash, drain flush, coil cleaning.', note:'Window-type ₱350/unit'},
                {icon:'ac_unit', name:'Aircon Repair', price:'₱400', pricingType:'checkup', checkupFee:400, desc:'AC not cooling, leaking, or noisy. Technician diagnoses issue first.', note:'Check-up fee deducted from final bill'},
                {icon:'ac_unit', name:'Aircon Install', price:'₱1,500', pricingType:'fixed', basePrice:1500, desc:'Split-type AC installation. Includes basic materials.', note:'Piping >3m extra'},
                {icon:'ac_unit', name:'Aircon Freon Charge', price:'₱800', pricingType:'fixed', basePrice:800, desc:'Refrigerant recharge for underperforming AC.', note:'R22/R410A included'},
                // Others
                {icon:'palette', name:'Painting', price:'₱120/sqm', pricingType:'fixed', basePrice:120, desc:'Interior/exterior painting. Labor rate per square meter.', note:'Paint materials extra'},
                {icon:'carpenter', name:'Carpentry', price:'₱400', pricingType:'checkup', checkupFee:400, desc:'Furniture repair, cabinet fixes, door adjustments. Quote after inspection.', note:'Check-up fee deducted from final bill'},
                {icon:'door_front', name:'Door/Lock Repair', price:'₱350', pricingType:'checkup', checkupFee:350, desc:'Door alignment, lock replacement, knob repair.', note:'Parts extra if needed'},
                {icon:'fire_extinguisher', name:'Pest Control', price:'₱1,500', pricingType:'fixed', basePrice:1500, desc:'General pest treatment for cockroaches, ants, mosquitoes.', note:'Up to 50sqm, termites extra'},
                {icon:'yard', name:'Garden/Lawn Care', price:'₱500', pricingType:'fixed', basePrice:500, desc:'Grass cutting, trimming, basic garden maintenance.', note:'Small to medium garden'},
                {icon:'directions_car', name:'Car Wash (Home)', price:'₱350', pricingType:'fixed', basePrice:350, desc:'Professional car wash at your doorstep. Exterior + interior.', note:'SUV/Van +₱100'}
            ],
            personal: [
                // Hair & Beauty
                {icon:'content_cut', name:'Haircut', price:'₱250', pricingType:'fixed', basePrice:250, desc:'Professional haircut at home. Includes basic styling.', note:'Hair color +₱500'},
                {icon:'content_cut‍', name:'Hair Color', price:'₱800', pricingType:'fixed', basePrice:800, desc:'Full hair coloring service at home. Includes treatment.', note:'Bleaching +₱500'},
                {icon:'spa‍', name:'Hair Treatment', price:'₱600', pricingType:'fixed', basePrice:600, desc:'Keratin, rebond, or hot oil treatment at home.', note:'Long hair +₱200'},
                {icon:'brush', name:'Manicure & Pedicure', price:'₱350', pricingType:'fixed', basePrice:350, desc:'Full mani-pedi with regular polish. Gel polish available.', note:'Gel +₱200, Nail art +₱150'},
                {icon:'face_retouching_natural', name:'Makeup', price:'₱1,200', pricingType:'fixed', basePrice:1200, desc:'Professional makeup for events. Includes false lashes.', note:'Bridal package ₱2,500'},
                {icon:'visibility', name:'Lash Extensions', price:'₱800', pricingType:'fixed', basePrice:800, desc:'Classic or volume lash extensions. Includes aftercare kit.', note:'Refill ₱400'},
                {icon:'hot_tub‍', name:'Facial Treatment', price:'₱500', pricingType:'fixed', basePrice:500, desc:'Deep cleansing facial with extraction and mask.', note:'Premium products +₱200'},
                {icon:'', name:'Waxing', price:'₱300', pricingType:'fixed', basePrice:300, desc:'Full body waxing available. Brazilian, legs, underarm.', note:'Full body ₱1,200'},
                // Wellness
                {icon:'spa', name:'Massage', price:'₱450', pricingType:'fixed', basePrice:450, desc:'1-hour full body massage at home. Swedish, Shiatsu, or Thai.', note:'₱450/hour'},
                {icon:'self_improvement', name:'Yoga Instructor', price:'₱700', pricingType:'fixed', basePrice:700, desc:'Private yoga session at home. All levels welcome.', note:'₱700/session'},
                {icon:'fitness_center', name:'Personal Trainer', price:'₱600', pricingType:'fixed', basePrice:600, desc:'1-hour personal training session at home or gym.', note:'₱600/session'},
                // Household Help
                {icon:'cleaning_services', name:'House Helper', price:'₱500/day', pricingType:'fixed', basePrice:500, desc:'Daily household help. Cleaning, laundry, errands.', note:'8-hour shift'},
                {icon:'restaurant', name:'House Cook', price:'₱600/day', pricingType:'fixed', basePrice:600, desc:'Personal chef for home cooking. Meal prep included.', note:'Groceries extra'},
                {icon:'child_care', name:'Babysitter', price:'₱500/day', pricingType:'fixed', basePrice:500, desc:'Experienced childcare provider. CPR certified available.', note:'8-hour shift'},
                {icon:'elderly', name:'Elderly Care', price:'₱600/day', pricingType:'fixed', basePrice:600, desc:'Companion and basic care for seniors. Non-medical.', note:'8-hour shift'},
                // Pets
                {icon:'pets', name:'Pet Grooming', price:'₱400', pricingType:'fixed', basePrice:400, desc:'Full groom for dogs/cats. Bath, haircut, nail trim.', note:'Large breeds +₱150'},
                {icon:'pets', name:'Pet Sitting', price:'₱350/day', pricingType:'fixed', basePrice:350, desc:'In-home pet care while you\'re away. Feeding, walks.', note:'Per pet'},
                {icon:'pets', name:'Dog Walking', price:'₱200', pricingType:'fixed', basePrice:200, desc:'30-minute to 1-hour dog walking service.', note:'Per walk'},
                // Others
                {icon:'photo_camera', name:'Photographer', price:'₱1,500', pricingType:'fixed', basePrice:1500, desc:'Event or portrait photography. 2-hour session.', note:'Edited photos included'},
                {icon:'cake', name:'Cake/Pastry Chef', price:'₱800', pricingType:'fixed', basePrice:800, desc:'Custom cakes and pastries for events.', note:'Price varies by design'}
            ],
            staffing: [
                // Food & Beverage
                {icon:'restaurant', name:'Restaurant Staff', price:'₱600/day', pricingType:'fixed', basePrice:600, desc:'Trained servers, kitchen helpers. 8-hour shift.', note:'Overtime ₱100/hr'},
                {icon:'restaurant', name:'Kitchen Staff', price:'₱650/day', pricingType:'fixed', basePrice:650, desc:'Line cooks, prep cooks, dishwashers.', note:'8-hour shift'},
                {icon:'local_bar', name:'Bartender', price:'₱700/day', pricingType:'fixed', basePrice:700, desc:'Professional bartenders for events or venues.', note:'Overtime ₱100/hr'},
                {icon:'coffee', name:'Barista', price:'₱600/day', pricingType:'fixed', basePrice:600, desc:'Trained coffee specialists for cafes or events.', note:'8-hour shift'},
                // Events
                {icon:'celebration', name:'Event Staff', price:'₱700/day', pricingType:'fixed', basePrice:700, desc:'Ushers, registration, coordination. Uniform provided.', note:'Overtime ₱100/hr'},
                {icon:'mic', name:'Event Host/Emcee', price:'₱2,500', pricingType:'fixed', basePrice:2500, desc:'Professional host for corporate or private events.', note:'Per event'},
                {icon:'headphones', name:'DJ Services', price:'₱3,000', pricingType:'fixed', basePrice:3000, desc:'Professional DJ with sound system for events.', note:'4-hour minimum'},
                {icon:'assignment', name:'Event Coordinator', price:'₱1,500/day', pricingType:'fixed', basePrice:1500, desc:'On-site event management and coordination.', note:'Full day'},
                // Warehouse & Logistics
                {icon:'inventory_2', name:'Warehouse Staff', price:'₱550/day', pricingType:'fixed', basePrice:550, desc:'Packers, sorters, inventory handlers.', note:'Heavy lifting +₱100'},
                {icon:'local_shipping', name:'Delivery Rider', price:'₱500/day', pricingType:'fixed', basePrice:500, desc:'Motorcycle delivery personnel with own vehicle.', note:'Fuel allowance included'},
                {icon:'apartment', name:'Moving Helpers', price:'₱500/day', pricingType:'fixed', basePrice:500, desc:'Lipat-bahay helpers. Loading, unloading, packing.', note:'Per person'},
                {icon:'local_shipping', name:'Driver', price:'₱600/day', pricingType:'fixed', basePrice:600, desc:'Licensed drivers for personal or business use.', note:'8-hour shift'},
                // Retail & Office
                {icon:'shopping_bag', name:'Retail Staff', price:'₱500/day', pricingType:'fixed', basePrice:500, desc:'Sales associates, cashiers, stockers.', note:'8-hour shift'},
                {icon:'work', name:'Office Admin', price:'₱600/day', pricingType:'fixed', basePrice:600, desc:'Data entry, filing, reception, admin support.', note:'8-hour shift'},
                {icon:'call', name:'Call Center Agent', price:'₱650/day', pricingType:'fixed', basePrice:650, desc:'Customer service and telemarketing support.', note:'8-hour shift'},
                {icon:'desktop_windows', name:'IT Support', price:'₱800/day', pricingType:'fixed', basePrice:800, desc:'Technical support, troubleshooting, setup.', note:'8-hour shift'},
                // Hospitality & Others
                {icon:'hotel', name:'Hospitality', price:'₱550/day', pricingType:'fixed', basePrice:550, desc:'Housekeeping, front desk, F&B service.', note:'8-hour shift'},
                {icon:'shield', name:'Security Guard', price:'₱700/day', pricingType:'fixed', basePrice:700, desc:'Licensed security guards. 8 or 12-hour shifts.', note:'12hr shift ₱950'},
                {icon:'person‍health_and_safety', name:'Caregiver', price:'₱700/day', pricingType:'fixed', basePrice:700, desc:'Trained caregivers for patients or elderly.', note:'8-hour shift'},
                {icon:'engineering', name:'General Labor', price:'₱500/day', pricingType:'fixed', basePrice:500, desc:'Manpower for construction, events, or projects.', note:'Per person'}
            ]
        };
        
        // ===== BOOKING DATA =====
        const bookingsData = [
            {id:1, service:'Plumbing Service', provider:'Juan Santos', avatar:'J', date:'Nov 28, 2025 • 2:00 PM', price:'₱750', status:'in-progress'},
            {id:2, service:'HVAC Installation', provider:'Carlos Mendez', avatar:'C', date:'Nov 28, 2025 • 4:30 PM', price:'₱1,500', status:'in-progress'},
            {id:3, service:'Home Cleaning', provider:'Maria Garcia', avatar:'M', date:'Nov 25, 2025 • 10:00 AM', price:'₱500', status:'completed'},
            {id:4, service:'Electrical Repair', provider:'Pedro Cruz', avatar:'P', date:'Nov 20, 2025 • 3:30 PM', price:'₱850', status:'completed'},
            {id:5, service:'House Painting', provider:'Miguel Reyes', avatar:'M', date:'Nov 29, 2025 • 9:00 AM', price:'₱2,200', status:'in-progress'},
            {id:6, service:'Haircut', provider:'Ana Torres', avatar:'A', date:'Nov 10, 2025 • 11:00 AM', price:'₱250', status:'cancelled'}
        ];
        
        // ===== MESSAGES DATA =====
        const messagesData = [
            {id:1, name:'Juan Santos', avatar:'J', preview:"I'm on my way, will arrive in 20 mins", time:'2 min', unread:2, online:true},
            {id:2, name:'Maria Garcia', avatar:'M', preview:'Thank you for the great review! ', time:'3 days', unread:0, online:false},
            {id:3, name:'Pedro Cruz', avatar:'P', preview:'The job is complete. Please check...', time:'1 week', unread:0, online:true}
        ];
        
        let currentService = null;
        let currentTab = 'home';
        let searchCategory = null; // Tracks which category is being viewed in search
        
        // ===== NAVIGATION =====
        function navigateTo(screenId, filterCategory = null) {
            document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
            document.getElementById('screen-' + screenId).classList.add('active');
            
            document.querySelectorAll('.nav-item').forEach(n => {
                n.classList.remove('active');
                if(n.dataset.screen === screenId) n.classList.add('active');
            });
            
            // Initialize screen content
            if(screenId === 'search') {
                document.getElementById('search-input').value = '';
                document.getElementById('search-input').focus();
                searchCategory = filterCategory; // Track current filter
                
                if(filterCategory && servicesData[filterCategory]) {
                    // Show only services from specific category
                    const titles = {home: 'Home Services', personal: 'Personal Services', staffing: 'Staffing Services'};
                    document.getElementById('search-label').textContent = titles[filterCategory] || 'All Services';
                    renderGrid(servicesData[filterCategory], 'search-grid');
                } else {
                    // Show all services
                    searchCategory = null;
                    document.getElementById('search-label').textContent = 'All Services';
                    renderGrid(Object.values(servicesData).flat(), 'search-grid');
                }
            } else if(screenId === 'activity') {
                renderBookings();
            } else if(screenId === 'messages') {
                renderMessages();
            }
        }
        
        // ===== SEE ALL SERVICES =====
        function seeAllServices() {
            // Navigate to search with current tab filter
            navigateTo('search', currentTab);
        }
        
        // ===== RENDER SERVICE GRID =====
        function renderGrid(services, containerId) {
            const container = document.getElementById(containerId);
            container.innerHTML = services.map(s => {
                const isCheckup = s.pricingType === 'checkup';
                const badgeClass = isCheckup ? 'checkup-badge' : 'fixed-badge';
                const badgeText = isCheckup ? 'search Check-up' : 'check Fixed Rate';
                return `
                <div class="service-card" onclick="openServiceModal('${h(s.icon)}', '${h(s.name)}', '${h(s.price)}', \`${h(s.desc)}\`, '${h(s.pricingType)}', ${s.checkupFee || 0}, ${s.basePrice || 0}, \`${h(s.note || '')}\`)">
                    <div class="service-icon">${h(s.icon)}</div>
                    <h3 class="service-name">${h(s.name)}</h3>
                    <p class="service-price">${isCheckup ? 'Check-up' : 'From'} ${h(s.price)}</p>
                    <span class="pricing-badge ${badgeClass}">${badgeText}</span>
                </div>
            `}).join('');
        }
        
        // ===== TAB SWITCHING =====
        function switchTab(tab, btn) {
            currentTab = tab;
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            
            const titles = {home: 'Home Services', personal: 'Personal Services', staffing: 'Staffing'};
            document.getElementById('services-title').textContent = titles[tab];
            
            const services = servicesData[tab];
            // Show first 6 services in main grid
            renderGrid(services.slice(0, 6), 'services-grid');
            // Show next 6 services in "More Services" grid
            renderGrid(services.slice(6, 12), 'more-services-grid');
        }
        
        // ===== RENDER BOOKINGS =====
        function renderBookings(filter = 'all') {
            const list = document.getElementById('booking-list');
            const filtered = filter === 'all' ? bookingsData : bookingsData.filter(b => b.status === filter);
            
            if(!filtered.length) {
                list.innerHTML = `
                    <div class="empty-state">
                        <div class="empty-icon">bar_chart</div>
                        <h3 class="empty-title">No Activity</h3>
                        <p class="empty-subtitle">No ${filter === 'in-progress' ? 'ongoing' : filter} services found</p>
                        <button class="empty-btn" onclick="navigateTo('home')">Book a Service</button>
                    </div>
                `;
                return;
            }
            
            const styles = {
                'completed': 'background:var(--primary-soft);color:var(--primary)',
                'in-progress': 'background:var(--warning-soft);color:var(--warning)',
                'cancelled': 'background:var(--error-soft);color:var(--error)'
            };
            
            const labels = {
                'completed': 'Completed',
                'in-progress': 'Ongoing',
                'cancelled': 'Cancelled'
            };
            
            list.innerHTML = filtered.map(b => `
                <div class="booking-card" onclick="showToast('View ${h(b.service)}')">
                    <div class="booking-card-header">
                        <span class="booking-card-service">${h(b.service)}</span>
                        <span class="booking-card-status" style="${styles[b.status]}">${labels[b.status] || ''}</span>
                    </div>
                    <div class="booking-card-info">
                        <div class="booking-card-avatar">${h(b.avatar)}</div>
                        <div class="booking-card-details">
                            <p class="booking-card-provider">${h(b.provider)}</p>
                            <p class="booking-card-date">${h(b.date)}</p>
                        </div>
                        <span class="booking-card-price">${h(b.price)}</span>
                    </div>
                </div>
            `).join('');
        }
        
        // ===== FILTER BOOKINGS =====
        function filterBookings(filter, btn) {
            document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            renderBookings(filter);
        }
        
        // ===== RENDER MESSAGES =====
        function renderMessages() {
            const list = document.getElementById('messages-list');
            
            if(!messagesData.length) {
                list.innerHTML = `
                    <div class="empty-state">
                        <div class="empty-icon">chat</div>
                        <h3 class="empty-title">No Messages</h3>
                        <p class="empty-subtitle">Start a conversation with providers</p>
                        <button class="empty-btn" onclick="navigateTo('home')">Book a Service</button>
                    </div>
                `;
                return;
            }
            
            list.innerHTML = messagesData.map(m => `
                <div class="message-item" onclick="showToast('Chat with ${h(m.name)}')">
                    <div class="message-avatar">
                        ${h(m.avatar)}
                        ${m.online ? '<div class="online-dot"></div>' : ''}
                    </div>
                    <div class="message-content">
                        <p class="message-name">${h(m.name)}</p>
                        <p class="message-preview">${h(m.preview)}</p>
                    </div>
                    <div class="message-meta">
                        <p class="message-time">${h(m.time)}</p>
                        ${m.unread ? `<div class="message-badge">${m.unread}</div>` : ''}
                    </div>
                </div>
            `).join('');
        }
        
        // ===== SEARCH HANDLER =====
        function handleSearch(query) {
            // Use category-specific or all services based on current filter
            const sourceServices = searchCategory && servicesData[searchCategory] 
                ? servicesData[searchCategory] 
                : Object.values(servicesData).flat();
            
            const filtered = query 
                ? sourceServices.filter(s => s.name.toLowerCase().includes(query.toLowerCase()) || 
                                  s.desc.toLowerCase().includes(query.toLowerCase()))
                : sourceServices;
            renderGrid(filtered, 'search-grid');
        }
        
        // ===== TOAST NOTIFICATION =====
        function showToast(msg) {
            const toast = document.getElementById('toast');
            toast.textContent = msg;
            toast.classList.add('show');
            setTimeout(() => toast.classList.remove('show'), 2500);
        }
        
        // ===== LOGOUT HANDLER =====
        function handleLogout() {
            if(confirm('Are you sure you want to logout?')) {
                showToast('Logged out successfully');
                setTimeout(() => navigateTo('home'), 1000);
            }
        }
        
        // ===== SERVICE MODAL =====
        function openServiceModal(icon, name, price, desc, pricingType, checkupFee, basePrice, note) {
            currentService = {icon, name, price, desc, pricingType, checkupFee, basePrice, note};
            
            document.getElementById('modal-icon').textContent = icon;
            document.getElementById('modal-title').textContent = name;
            document.getElementById('modal-subtitle').textContent = currentTab === 'staffing' ? 'Staffing' : currentTab === 'personal' ? 'Personal Service' : 'Home Service';
            document.getElementById('modal-description').textContent = desc;
            
            const pricingBadge = document.getElementById('pricing-type-badge');
            const pricingBreakdown = document.getElementById('pricing-breakdown');
            const modalBtnText = document.getElementById('modal-btn-text');
            const modalDisclaimer = document.getElementById('modal-disclaimer');
            const modalNote = document.getElementById('modal-note');
            const modalNoteText = document.getElementById('modal-note-text');
            
            if (pricingType === 'checkup') {
                // Check-up pricing model
                pricingBadge.textContent = 'search Diagnostic Check-up Required';
                pricingBadge.className = 'pricing-type-badge checkup';
                
                pricingBreakdown.innerHTML = `
                    <div class="pricing-row">
                        <span class="label">Check-up Fee</span>
                        <span class="value highlight">${sfFmt(checkupFee)}</span>
                    </div>
                    <div class="pricing-row">
                        <span class="label">On-site inspection & quotation</span>
                        <span class="value">Included</span>
                    </div>
                    <p class="pricing-note">lightbulb Final price quoted after inspection. Check-up fee deducted if you proceed.</p>
                `;
                
                modalBtnText.textContent = `Book Check-up • '+sfFmt(checkupFee)+'`;
                modalDisclaimer.textContent = 'Check-up fee is deducted from the final bill if you approve the repair quotation.';
                modalDisclaimer.style.display = 'block';
                
            } else {
                // Fixed rate pricing model
                pricingBadge.textContent = 'check Fixed Rate Service';
                pricingBadge.className = 'pricing-type-badge fixed';
                
                pricingBreakdown.innerHTML = `
                    <div class="pricing-row">
                        <span class="label">Service Fee (Labor)</span>
                        <span class="value highlight">${price}</span>
                    </div>
                    <div class="pricing-row">
                        <span class="label">Materials/Supplies</span>
                        <span class="value">If needed (quoted)</span>
                    </div>
                    <p class="pricing-note">check No surprises. Labor cost is fixed. Materials charged at cost if required.</p>
                `;
                
                modalBtnText.textContent = `Book Now • ${price}`;
                modalDisclaimer.textContent = 'Additional materials, if needed, will be quoted before use.';
                modalDisclaimer.style.display = 'block';
            }
            
            // Show note if exists
            if (note) {
                modalNote.style.display = 'flex';
                modalNoteText.textContent = note;
            } else {
                modalNote.style.display = 'none';
            }
            
            document.getElementById('service-modal').classList.add('active');
        }
        
        function closeModal(event) {
            if(event.target === event.currentTarget) {
                document.getElementById('service-modal').classList.remove('active');
            }
        }
        
        function bookService() {
            document.getElementById('service-modal').classList.remove('active');
            
            if (currentService.pricingType === 'checkup') {
                showToast(`Booking check-up for ${currentService.name}...`);
                setTimeout(() => {
                    showToast('Check-up booked! Technician will inspect & provide quote. search');
                }, 1500);
            } else {
                showToast(`Booking ${currentService.name}...`);
                setTimeout(() => {
                    showToast('Service booked successfully! celebration');
                }, 1500);
            }
        }
        
        function openBookingModal() {
            showToast('Quick book - Select a service category');
        }
        
        // ===== INITIALIZE APP =====
        document.addEventListener('DOMContentLoaded', function() {
            // Set greeting based on time
            const hour = new Date().getHours();
            let greeting = 'Good Morning,';
            if(hour >= 12 && hour < 17) greeting = 'Good Afternoon,';
            else if(hour >= 17) greeting = 'Good Evening,';
            document.getElementById('greeting-text').textContent = greeting;
            
            // Render initial services (6 main + 6 more)
            renderGrid(servicesData.home.slice(0, 6), 'services-grid');
            renderGrid(servicesData.home.slice(6, 12), 'more-services-grid');
        });


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  // Header buttons
  elById('notifBtn') && elById('notifBtn').addEventListener('click', function() { showToast('You have 3 notifications'); });
  elById('avatarBtn') && elById('avatarBtn').addEventListener('click', function() { navigateTo('profile'); });

  // Active booking card
  elById('activeBookingCard') && elById('activeBookingCard').addEventListener('click', function() { showToast('Tracking booking SF-PLM-847291'); });

  // Service tab buttons — delegate via data-tab
  document.querySelectorAll('.tab-btn[data-tab]').forEach(function(btn) {
    btn.addEventListener('click', function() { switchTab(this.dataset.tab, this); });
  });

  // See all services
  elById('seeAllBtn') && elById('seeAllBtn').addEventListener('click', function() { seeAllServices(); });

  // Promo ad cards — delegate via data-promo
  document.querySelectorAll('[data-promo]').forEach(function(card) {
    var msgs = { 'first-booking': '20% off first booking!', 'aircon-deal': 'Aircon cleaning promo!', 'partner-offer': 'Partner merchant offer' };
    card.addEventListener('click', function() { showToast(msgs[this.dataset.promo] || 'Promo details'); });
  });

  // Provider banner
  elById('providerBanner') && elById('providerBanner').addEventListener('click', function() { showToast('Become a SwiftFix provider!'); });

  // Bookings search
  elById('searchBookingsBtn') && elById('searchBookingsBtn').addEventListener('click', function() { showToast('Search bookings'); });

  // Bookings filter buttons — delegate via data-filter
  document.querySelectorAll('.filter-btn[data-filter]').forEach(function(btn) {
    btn.addEventListener('click', function() { filterBookings(this.dataset.filter, this); });
  });

  // Messages new button
  elById('newMessageBtn') && elById('newMessageBtn').addEventListener('click', function() { showToast('New message'); });

  // Profile avatar
  elById('profileAvatarBtn') && elById('profileAvatarBtn').addEventListener('click', function() { showToast('Change profile photo'); });

  // Profile stats — delegate via data-action
  document.querySelectorAll('.stat-item[data-action]').forEach(function(el) {
    el.addEventListener('click', function() {
      var action = this.dataset.action;
      if (action === 'activity') { navigateTo('activity'); }
      else if (action === 'rating') { showToast('Your rating is 4.9'); }
      else if (action === 'savings') { showToast('You saved ₱2,400!'); }
    });
  });

  // Profile menu items — delegate via data-action
  document.querySelectorAll('.menu-item[data-action]').forEach(function(el) {
    el.addEventListener('click', function() {
      var action = this.dataset.action;
      if (action === 'activity') { navigateTo('activity'); }
      else {
        var msgs = { 'payment-methods': 'Payment Methods', 'saved-addresses': 'Saved Addresses', 'notification-settings': 'Notification Settings', 'help-support': 'Help & Support', 'settings': 'Settings' };
        showToast(msgs[action] || 'Coming soon');
      }
    });
  });

  // Logout
  elById('logoutBtn') && elById('logoutBtn').addEventListener('click', function() { handleLogout(); });

  // Back button (from detail screens)
  elById('backBtn') && elById('backBtn').addEventListener('click', function() { navigateTo('home'); });

  // Search input
  elById('search-input') && elById('search-input').addEventListener('input', function(e) { handleSearch(this.value); });

  // Modal
  elById('service-modal') && elById('service-modal').addEventListener('click', function(e) { closeModal(event); });
  elById('modal-book-btn') && elById('modal-book-btn').addEventListener('click', function(e) { bookService(); });
});
