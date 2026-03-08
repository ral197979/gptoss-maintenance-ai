import { Router } from 'express';
import { fintechController } from '../controllers/fintech.controller';
import { authenticate, authorize } from '../middleware/auth.middleware';

const router = Router();

// All routes require authentication
router.use(authenticate);

// ==========================================
// CREDIT PROFILE & SCORING
// ==========================================

// Get credit profile
router.get('/credit/profile', fintechController.getCreditProfile);

// Update credit score
router.post('/credit/update', fintechController.updateCreditScore);

// ==========================================
// MICRO-LOANS
// ==========================================

// Apply for loan
router.post('/loans/apply', fintechController.applyForLoan);

// Get all loans
router.get('/loans', fintechController.getLoans);

// Get loan details
router.get('/loans/:loanId', fintechController.getLoanDetails);

// Make payment
router.post('/loans/:loanId/payment', fintechController.makeLoanPayment);

// ==========================================
// PARAMETRIC INSURANCE
// ==========================================

// Get insurance quote
router.post('/insurance/quote', fintechController.getInsuranceQuote);

// Purchase insurance
router.post('/insurance/purchase', fintechController.purchaseInsurance);

// Get all policies
router.get('/insurance/policies', fintechController.getInsurancePolicies);

// Get policy details
router.get('/insurance/policies/:policyId', fintechController.getPolicyDetails);

// File claim
router.post('/insurance/policies/:policyId/claim', fintechController.fileInsuranceClaim);

// Get all claims
router.get('/insurance/claims', fintechController.getClaims);

// ==========================================
// ADMIN / MONITORING (Protected)
// ==========================================

// SECURITY: Admin-only endpoints require ADMIN role authorization
// Monitor triggers (cron job endpoint)
router.post('/admin/monitor-triggers', authorize('ADMIN'), fintechController.monitorTriggers);

// Check overdue loans (cron job endpoint)
router.post('/admin/check-overdue', authorize('ADMIN'), fintechController.checkOverdueLoans);

// Get statistics
router.get('/admin/statistics', authorize('ADMIN'), fintechController.getStatistics);

export default router;
