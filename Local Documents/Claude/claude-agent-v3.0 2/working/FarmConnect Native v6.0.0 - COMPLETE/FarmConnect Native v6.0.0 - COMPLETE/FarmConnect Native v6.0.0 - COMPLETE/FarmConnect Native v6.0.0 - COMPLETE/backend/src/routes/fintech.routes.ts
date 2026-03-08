import { Router } from 'express';
import { fintechController } from '../controllers/fintech.controller';
import { authenticate, authorize } from '../middleware/auth.middleware';

const router = Router();

// All routes require authentication
router.use(authenticate);

// ==========================================
// CREDIT PROFILE & SCORING
// ==========================================

// Credit, loans, and insurance routes require FARMER or ADMIN role
const farmerOrAdmin = authorize('FARMER', 'ADMIN');

// Get credit profile
router.get('/credit/profile', farmerOrAdmin, fintechController.getCreditProfile);

// Update credit score
router.post('/credit/update', farmerOrAdmin, fintechController.updateCreditScore);

// ==========================================
// MICRO-LOANS
// ==========================================

// Apply for loan
router.post('/loans/apply', farmerOrAdmin, fintechController.applyForLoan);

// Get all loans
router.get('/loans', farmerOrAdmin, fintechController.getLoans);

// Get loan details
router.get('/loans/:loanId', farmerOrAdmin, fintechController.getLoanDetails);

// Make payment
router.post('/loans/:loanId/payment', farmerOrAdmin, fintechController.makeLoanPayment);

// ==========================================
// PARAMETRIC INSURANCE
// ==========================================

// Get insurance quote
router.post('/insurance/quote', farmerOrAdmin, fintechController.getInsuranceQuote);

// Purchase insurance
router.post('/insurance/purchase', farmerOrAdmin, fintechController.purchaseInsurance);

// Get all policies
router.get('/insurance/policies', farmerOrAdmin, fintechController.getInsurancePolicies);

// Get policy details
router.get('/insurance/policies/:policyId', farmerOrAdmin, fintechController.getPolicyDetails);

// File claim
router.post('/insurance/policies/:policyId/claim', farmerOrAdmin, fintechController.fileInsuranceClaim);

// Get all claims
router.get('/insurance/claims', farmerOrAdmin, fintechController.getClaims);

// ==========================================
// ADMIN / MONITORING (Protected)
// ==========================================

// Monitor triggers (cron job endpoint)
router.post('/admin/monitor-triggers', authorize('ADMIN'), fintechController.monitorTriggers);

// Check overdue loans (cron job endpoint)
router.post('/admin/check-overdue', authorize('ADMIN'), fintechController.checkOverdueLoans);

// Get statistics
router.get('/admin/statistics', authorize('ADMIN'), fintechController.getStatistics);

export default router;
