"""
SwiftFix v22.0.0 - Automated Invoicing with QuickBooks Sync
Automatic invoice generation and accounting software integration

NEW FEATURE: Generate professional invoices automatically when jobs complete,
sync with QuickBooks Online and Xero, track payments, send reminders, and
maintain accurate financial records for tax purposes.
"""

from flask import Blueprint, request, jsonify, g
from datetime import datetime, timedelta
# bson/pymongo removed in v25.5.0 — app uses PostgreSQL/SQLAlchemy only.
# ObjectId shim: generate hex IDs compatible with existing code.
try:
    from bson import ObjectId
except ImportError:
    import uuid as _uuid
    class ObjectId(str):
        """Minimal ObjectId shim — generates uuid4 hex strings."""
        def __new__(cls, oid=None):
            return str.__new__(cls, oid if oid else _uuid.uuid4().hex)
from typing import Dict, List, Optional
from enum import Enum
import logging
import requests
from decimal import Decimal

from backend.extensions import db
from backend.middleware.auth import require_auth, require_admin
from backend.utils.notifications import send_notification

invoicing_bp = Blueprint('invoicing', __name__, url_prefix='/api/v1/invoicing')
logger = logging.getLogger(__name__)


class InvoiceStatus(Enum):
    """Invoice status"""
    DRAFT = 'draft'
    SENT = 'sent'
    PAID = 'paid'
    PARTIALLY_PAID = 'partially_paid'
    OVERDUE = 'overdue'
    CANCELLED = 'cancelled'


class PaymentMethod(Enum):
    """Payment methods"""
    STRIPE = 'stripe'
    CASH = 'cash'
    CHECK = 'check'
    BANK_TRANSFER = 'bank_transfer'
    OTHER = 'other'


class AccountingSoftware(Enum):
    """Supported accounting software"""
    QUICKBOOKS = 'quickbooks'
    XERO = 'xero'
    FRESHBOOKS = 'freshbooks'
    WAVE = 'wave'


class InvoiceManager:
    """Manager for automated invoicing"""
    
    # Invoice settings
    AUTO_GENERATE_ON_COMPLETION = True
    AUTO_SEND = True
    PAYMENT_TERMS_DAYS = 30
    SEND_REMINDERS = True
    REMINDER_DAYS = [7, 3, 1]  # Days before due date
    LATE_FEE_ENABLED = False
    LATE_FEE_PERCENTAGE = 1.5  # 1.5% per month
    
    def __init__(self, tenant_id: str):
        self.tenant_id = tenant_id
        self.config = self._load_config()
    
    def _load_config(self) -> Dict:
        """Load tenant invoicing configuration"""
        tenant = db.tenants.find_one(
            {'tenant_id': self.tenant_id},
            {'invoicing_config': 1}
        )
        
        if tenant and 'invoicing_config' in tenant:
            return tenant['invoicing_config']
        
        return {
            'enabled': True,
            'auto_generate': self.AUTO_GENERATE_ON_COMPLETION,
            'auto_send': self.AUTO_SEND,
            'payment_terms_days': self.PAYMENT_TERMS_DAYS,
            'invoice_prefix': 'INV',
            'next_invoice_number': 1001,
            'tax_rate': 0.0,
            'currency': 'USD',
            'accounting_integration': None,
            'bank_account': {
                'account_name': '',
                'account_number': '',
                'routing_number': '',
                'bank_name': ''
            },
            'invoice_footer': 'Thank you for your business!'
        }
    
    def generate_invoice(
        self,
        booking_id: str,
        line_items: List[Dict] = None,
        notes: str = None
    ) -> Dict:
        """Generate invoice for completed booking"""
        
        booking = db.bookings.find_one({'booking_id': booking_id})
        
        if not booking:
            raise ValueError("Booking not found")
        
        # Get customer info
        customer = db.users.find_one({'user_id': booking['customer_id']})
        
        # Get provider info
        provider = db.providers.find_one({'provider_id': booking['provider_id']})
        
        # Generate invoice number
        invoice_number = self._generate_invoice_number()
        
        # Calculate line items
        if not line_items:
            line_items = [
                {
                    'description': booking.get('service_name', 'Service'),
                    'quantity': 1,
                    'unit_price': float(booking['price']),
                    'amount': float(booking['price'])
                }
            ]
        
        # Calculate totals
        subtotal = sum(item['amount'] for item in line_items)
        tax_amount = subtotal * self.config.get('tax_rate', 0.0)
        total = subtotal + tax_amount
        
        invoice_data = {
            'invoice_id': str(ObjectId()),
            'tenant_id': self.tenant_id,
            'invoice_number': invoice_number,
            'booking_id': booking_id,
            'customer_id': booking['customer_id'],
            'customer_info': {
                'name': customer.get('name', ''),
                'email': customer.get('email', ''),
                'phone': customer.get('phone', ''),
                'address': customer.get('address', {})
            },
            'provider_id': booking['provider_id'],
            'provider_info': {
                'name': provider.get('name', ''),
                'business_name': provider.get('business_name', ''),
                'email': provider.get('email', ''),
                'phone': provider.get('phone', ''),
                'address': provider.get('business_address', {})
            },
            'line_items': line_items,
            'subtotal': subtotal,
            'tax_rate': self.config.get('tax_rate', 0.0),
            'tax_amount': tax_amount,
            'total': total,
            'currency': self.config.get('currency', 'USD'),
            'status': InvoiceStatus.DRAFT.value,
            'issued_date': datetime.now(),
            'due_date': datetime.now() + timedelta(days=self.config['payment_terms_days']),
            'payment_method': None,
            'paid_date': None,
            'paid_amount': 0.0,
            'notes': notes or '',
            'footer': self.config.get('invoice_footer', ''),
            'created_at': datetime.now(),
            'updated_at': datetime.now()
        }
        
        # Save invoice
        db.invoices.insert_one(invoice_data)
        
        # Update booking with invoice reference
        db.bookings.update_one(
            {'booking_id': booking_id},
            {'$set': {'invoice_id': invoice_data['invoice_id']}}
        )
        
        # Auto-send if configured
        if self.config.get('auto_send'):
            self.send_invoice(invoice_data['invoice_id'])
        
        # Sync with accounting software if configured
        if self.config.get('accounting_integration'):
            self._sync_to_accounting(invoice_data)
        
        logger.info(f"Invoice generated: {invoice_number} for booking {booking_id}")
        
        return invoice_data
    
    def _generate_invoice_number(self) -> str:
        """Generate unique invoice number"""
        
        prefix = self.config.get('invoice_prefix', 'INV')
        next_number = self.config.get('next_invoice_number', 1001)
        
        invoice_number = f"{prefix}-{next_number:05d}"
        
        # Increment for next invoice
        db.tenants.update_one(
            {'tenant_id': self.tenant_id},
            {'$inc': {'invoicing_config.next_invoice_number': 1}}
        )
        
        return invoice_number
    
    def send_invoice(self, invoice_id: str) -> Dict:
        """Send invoice to customer via email"""
        
        invoice = db.invoices.find_one({'invoice_id': invoice_id})
        
        if not invoice:
            raise ValueError("Invoice not found")
        
        # Update status
        db.invoices.update_one(
            {'invoice_id': invoice_id},
            {
                '$set': {
                    'status': InvoiceStatus.SENT.value,
                    'sent_date': datetime.now()
                }
            }
        )
        
        # Send email with PDF attachment
        try:
            from backend.utils.pdf_generator import generate_invoice_pdf
            from flask_mail import Message
            from backend.utils.email_notifications import mail

            # Build a minimal invoice-like dict for the PDF generator
            invoice_dict = {
                'invoice_number': invoice.get('invoice_number', str(invoice_id)),
                'issue_date':     invoice.get('issue_date', ''),
                'due_date':       str(invoice.get('due_date', '')[:10]) if invoice.get('due_date') else '',
                'status':         invoice.get('status', 'sent'),
                'customer_name':  invoice.get('customer_name', ''),
                'customer_email': invoice.get('customer_email', ''),
                'customer_address': invoice.get('customer_address', ''),
                'currency':       invoice.get('currency', 'PHP'),
                'subtotal':       float(invoice.get('subtotal', 0)),
                'tax_total':      float(invoice.get('tax_total', 0)),
                'discount_total': float(invoice.get('discount_total', 0)),
                'total':          float(invoice.get('total', 0)),
                'amount_paid':    float(invoice.get('amount_paid', 0)),
                'line_items':     invoice.get('line_items', []),
                'notes':          invoice.get('notes', ''),
                'payment_instructions': invoice.get('payment_instructions', ''),
                'booking_id':     invoice.get('booking_id', ''),
            }

            pdf_bytes = generate_invoice_pdf(invoice_dict)
            filename  = f"SwiftFix_{invoice_dict['invoice_number']}.pdf"
            cust_email = invoice_dict['customer_email']
            cust_name  = invoice_dict['customer_name']

            msg = Message(
                subject=f"Invoice {invoice_dict['invoice_number']} from SwiftFix",
                recipients=[cust_email],
                body=(
                    f"Dear {cust_name},\n\n"
                    f"Please find your invoice {invoice_dict['invoice_number']} attached.\n"
                    f"Amount Due: {invoice_dict['currency']} {invoice_dict['total']:,.2f}\n"
                    f"Due Date: {invoice_dict['due_date']}\n\n"
                    "Thank you for choosing SwiftFix!\n"
                    "support@swiftfix.ph | +63 2 8888 7777"
                ),
            )
            msg.attach(filename, "application/pdf", pdf_bytes)
            mail.send(msg)
            logger.info("Invoice PDF emailed: %s → %s", invoice_dict['invoice_number'], cust_email)
        except Exception as _email_err:
            logger.warning("Invoice email/PDF failed (non-fatal): %s", _email_err)
        
        # Send in-app notification
        send_notification(
            user_id=invoice['customer_id'],
            title=f"Invoice {invoice['invoice_number']} Ready",
            message=f"Your invoice for ${invoice['total']:.2f} is ready. Due {invoice['due_date'].strftime('%Y-%m-%d')}.",
            type='invoice_sent',
            data={'invoice_id': invoice_id}
        )
        
        logger.info(f"Invoice sent: {invoice['invoice_number']}")
        
        return {'success': True, 'sent_date': datetime.now()}
    
    def record_payment(
        self,
        invoice_id: str,
        amount: float,
        payment_method: str,
        transaction_id: str = None,
        notes: str = None
    ) -> Dict:
        """Record payment against invoice"""
        
        invoice = db.invoices.find_one({'invoice_id': invoice_id})
        
        if not invoice:
            raise ValueError("Invoice not found")
        
        # Calculate new paid amount
        new_paid_amount = invoice['paid_amount'] + amount
        
        # Determine new status
        if new_paid_amount >= invoice['total']:
            new_status = InvoiceStatus.PAID.value
            paid_date = datetime.now()
        elif new_paid_amount > 0:
            new_status = InvoiceStatus.PARTIALLY_PAID.value
            paid_date = None
        else:
            new_status = invoice['status']
            paid_date = None
        
        # Record payment
        payment_record = {
            'payment_id': str(ObjectId()),
            'invoice_id': invoice_id,
            'amount': amount,
            'payment_method': payment_method,
            'transaction_id': transaction_id,
            'notes': notes,
            'paid_at': datetime.now()
        }
        
        db.invoice_payments.insert_one(payment_record)
        
        # Update invoice
        db.invoices.update_one(
            {'invoice_id': invoice_id},
            {
                '$set': {
                    'status': new_status,
                    'paid_amount': new_paid_amount,
                    'paid_date': paid_date,
                    'updated_at': datetime.now()
                },
                '$push': {'payments': payment_record['payment_id']}
            }
        )
        
        # Notify customer
        if new_status == InvoiceStatus.PAID.value:
            send_notification(
                user_id=invoice['customer_id'],
                title="Payment Received!",
                message=f"Thank you! Payment of ${amount:.2f} received for invoice {invoice['invoice_number']}.",
                type='payment_received'
            )
        
        # Sync with accounting software
        if self.config.get('accounting_integration'):
            self._sync_payment_to_accounting(invoice_id, payment_record)
        
        logger.info(f"Payment recorded: ${amount} for invoice {invoice['invoice_number']}")
        
        return payment_record
    
    def send_payment_reminder(self, invoice_id: str) -> Dict:
        """Send payment reminder for unpaid invoice"""
        
        invoice = db.invoices.find_one({'invoice_id': invoice_id})
        
        if not invoice:
            raise ValueError("Invoice not found")
        
        if invoice['status'] in [InvoiceStatus.PAID.value, InvoiceStatus.CANCELLED.value]:
            return {'success': False, 'reason': 'Invoice not applicable for reminder'}
        
        days_until_due = (invoice['due_date'] - datetime.now()).days
        
        if days_until_due < 0:
            message = f"Invoice {invoice['invoice_number']} is {abs(days_until_due)} days overdue. Please pay ${invoice['total'] - invoice['paid_amount']:.2f}."
        else:
            message = f"Reminder: Invoice {invoice['invoice_number']} for ${invoice['total'] - invoice['paid_amount']:.2f} is due in {days_until_due} days."
        
        send_notification(
            user_id=invoice['customer_id'],
            title="Payment Reminder",
            message=message,
            type='payment_reminder',
            data={'invoice_id': invoice_id}
        )
        
        # Record reminder sent
        db.invoices.update_one(
            {'invoice_id': invoice_id},
            {
                '$push': {
                    'reminders_sent': {
                        'date': datetime.now(),
                        'days_until_due': days_until_due
                    }
                }
            }
        )
        
        return {'success': True, 'reminder_sent': datetime.now()}
    
    def check_overdue_invoices(self) -> List[Dict]:
        """Find and mark overdue invoices"""
        
        today = datetime.now()
        
        overdue_invoices = list(db.invoices.find({
            'tenant_id': self.tenant_id,
            'status': {'$in': [InvoiceStatus.SENT.value, InvoiceStatus.PARTIALLY_PAID.value]},
            'due_date': {'$lt': today}
        }))
        
        for invoice in overdue_invoices:
            # Mark as overdue
            db.invoices.update_one(
                {'invoice_id': invoice['invoice_id']},
                {'$set': {'status': InvoiceStatus.OVERDUE.value}}
            )
            
            # Send overdue notification
            send_notification(
                user_id=invoice['customer_id'],
                title="Invoice Overdue",
                message=f"Invoice {invoice['invoice_number']} is now overdue. Please pay ${invoice['total'] - invoice['paid_amount']:.2f} as soon as possible.",
                type='invoice_overdue',
                data={'invoice_id': invoice['invoice_id']}
            )
        
        return overdue_invoices
    
    def _sync_to_accounting(self, invoice: Dict):
        """Sync invoice to accounting software"""
        
        integration = self.config.get('accounting_integration')
        
        if not integration:
            return
        
        if integration['provider'] == AccountingSoftware.QUICKBOOKS.value:
            client = QuickBooksClient(integration['credentials'])
            client.create_invoice(invoice)
        elif integration['provider'] == AccountingSoftware.XERO.value:
            client = XeroClient(integration['credentials'])
            client.create_invoice(invoice)
    
    def _sync_payment_to_accounting(self, invoice_id: str, payment: Dict):
        """Sync payment to accounting software"""
        
        integration = self.config.get('accounting_integration')
        
        if not integration:
            return
        
        if integration['provider'] == AccountingSoftware.QUICKBOOKS.value:
            client = QuickBooksClient(integration['credentials'])
            client.record_payment(invoice_id, payment)
        elif integration['provider'] == AccountingSoftware.XERO.value:
            client = XeroClient(integration['credentials'])
            client.record_payment(invoice_id, payment)


class QuickBooksClient:
    """QuickBooks Online API client"""
    
    BASE_URL = 'https://quickbooks.api.intuit.com/v3'
    
    def __init__(self, credentials: Dict):
        self.credentials = credentials
        self.company_id = credentials['company_id']
        self.access_token = credentials['access_token']
    
    def _get_headers(self) -> Dict:
        return {
            'Authorization': f'Bearer {self.access_token}',
            'Accept': 'application/json',
            'Content-Type': 'application/json'
        }
    
    def create_invoice(self, invoice_data: Dict) -> Dict:
        """Create invoice in QuickBooks"""
        
        # Find or create customer
        customer_id = self._find_or_create_customer(invoice_data['customer_info'])
        
        # Format invoice for QuickBooks
        qb_invoice = {
            'CustomerRef': {'value': customer_id},
            'Line': [
                {
                    'DetailType': 'SalesItemLineDetail',
                    'Amount': item['amount'],
                    'SalesItemLineDetail': {
                        'ItemRef': {'value': '1'},  # Default service item
                        'Qty': item['quantity'],
                        'UnitPrice': item['unit_price']
                    },
                    'Description': item['description']
                }
                for item in invoice_data['line_items']
            ],
            'TxnDate': invoice_data['issued_date'].strftime('%Y-%m-%d'),
            'DueDate': invoice_data['due_date'].strftime('%Y-%m-%d'),
            'PrivateNote': invoice_data.get('notes', '')
        }
        
        response = requests.post(
            f"{self.BASE_URL}/company/{self.company_id}/invoice",
            headers=self._get_headers(),
            json=qb_invoice
        )
        response.raise_for_status()
        
        qb_invoice_data = response.json()['Invoice']
        
        # Store QuickBooks ID in our database
        db.invoices.update_one(
            {'invoice_id': invoice_data['invoice_id']},
            {'$set': {'quickbooks_id': qb_invoice_data['Id']}}
        )
        
        return qb_invoice_data
    
    def _find_or_create_customer(self, customer_info: Dict) -> str:
        """Find existing customer or create new one"""
        
        # Search for customer by email
        response = requests.get(
            f"{self.BASE_URL}/company/{self.company_id}/query",
            headers=self._get_headers(),
            params={'query': "SELECT * FROM Customer WHERE PrimaryEmailAddr = '{}'".format(
                str(customer_info['email']).replace("'", "\\'")
            )}
        )
        
        if response.status_code == 200:
            result = response.json()
            if result.get('QueryResponse') and result['QueryResponse'].get('Customer'):
                return result['QueryResponse']['Customer'][0]['Id']
        
        # Create new customer
        customer = {
            'DisplayName': customer_info['name'],
            'PrimaryEmailAddr': {'Address': customer_info['email']},
            'PrimaryPhone': {'FreeFormNumber': customer_info.get('phone', '')}
        }
        
        response = requests.post(
            f"{self.BASE_URL}/company/{self.company_id}/customer",
            headers=self._get_headers(),
            json=customer
        )
        response.raise_for_status()
        
        return response.json()['Customer']['Id']
    
    def record_payment(self, invoice_id: str, payment: Dict) -> Dict:
        """Record payment in QuickBooks"""
        
        # Get QuickBooks invoice ID
        invoice = db.invoices.find_one({'invoice_id': invoice_id})
        qb_invoice_id = invoice.get('quickbooks_id')
        
        if not qb_invoice_id:
            raise ValueError("Invoice not synced to QuickBooks")
        
        # Create payment in QuickBooks
        qb_payment = {
            'CustomerRef': {'value': invoice['customer_info']['qb_id']},
            'TotalAmt': payment['amount'],
            'Line': [{
                'Amount': payment['amount'],
                'LinkedTxn': [{
                    'TxnId': qb_invoice_id,
                    'TxnType': 'Invoice'
                }]
            }]
        }
        
        response = requests.post(
            f"{self.BASE_URL}/company/{self.company_id}/payment",
            headers=self._get_headers(),
            json=qb_payment
        )
        response.raise_for_status()
        
        return response.json()


class XeroClient:
    """Xero API client"""
    
    BASE_URL = 'https://api.xero.com/api.xro/2.0'
    
    def __init__(self, credentials: Dict):
        self.credentials = credentials
        self.access_token = credentials['access_token']
        self.tenant_id = credentials['tenant_id']
    
    def _get_headers(self) -> Dict:
        return {
            'Authorization': f'Bearer {self.access_token}',
            'xero-tenant-id': self.tenant_id,
            'Accept': 'application/json',
            'Content-Type': 'application/json'
        }
    
    def create_invoice(self, invoice_data: Dict) -> Dict:
        """Create invoice in Xero"""
        
        # Find or create contact
        contact_id = self._find_or_create_contact(invoice_data['customer_info'])
        
        # Format invoice for Xero
        xero_invoice = {
            'Type': 'ACCREC',
            'Contact': {'ContactID': contact_id},
            'Date': invoice_data['issued_date'].strftime('%Y-%m-%d'),
            'DueDate': invoice_data['due_date'].strftime('%Y-%m-%d'),
            'LineItems': [
                {
                    'Description': item['description'],
                    'Quantity': item['quantity'],
                    'UnitAmount': item['unit_price'],
                    'AccountCode': '200'  # Default revenue account
                }
                for item in invoice_data['line_items']
            ],
            'Reference': invoice_data['invoice_number'],
            'Status': 'SUBMITTED'
        }
        
        response = requests.post(
            f"{self.BASE_URL}/Invoices",
            headers=self._get_headers(),
            json={'Invoices': [xero_invoice]}
        )
        response.raise_for_status()
        
        xero_invoice_data = response.json()['Invoices'][0]
        
        # Store Xero ID
        db.invoices.update_one(
            {'invoice_id': invoice_data['invoice_id']},
            {'$set': {'xero_id': xero_invoice_data['InvoiceID']}}
        )
        
        return xero_invoice_data
    
    def _find_or_create_contact(self, customer_info: Dict) -> str:
        """Find existing contact or create new one"""
        
        # Search by email
        response = requests.get(
            f"{self.BASE_URL}/Contacts",
            headers=self._get_headers(),
            params={'where': f'EmailAddress=="{customer_info["email"]}"'}
        )
        
        if response.status_code == 200:
            contacts = response.json().get('Contacts', [])
            if contacts:
                return contacts[0]['ContactID']
        
        # Create new contact
        contact = {
            'Name': customer_info['name'],
            'EmailAddress': customer_info['email'],
            'Phones': [{
                'PhoneType': 'DEFAULT',
                'PhoneNumber': customer_info.get('phone', '')
            }]
        }
        
        response = requests.post(
            f"{self.BASE_URL}/Contacts",
            headers=self._get_headers(),
            json={'Contacts': [contact]}
        )
        response.raise_for_status()
        
        return response.json()['Contacts'][0]['ContactID']
    
    def record_payment(self, invoice_id: str, payment: Dict) -> Dict:
        """Record payment in Xero"""
        
        invoice = db.invoices.find_one({'invoice_id': invoice_id})
        xero_invoice_id = invoice.get('xero_id')
        
        if not xero_invoice_id:
            raise ValueError("Invoice not synced to Xero")
        
        xero_payment = {
            'Invoice': {'InvoiceID': xero_invoice_id},
            'Account': {'Code': '001'},  # Bank account
            'Date': payment['paid_at'].strftime('%Y-%m-%d'),
            'Amount': payment['amount']
        }
        
        response = requests.post(
            f"{self.BASE_URL}/Payments",
            headers=self._get_headers(),
            json={'Payments': [xero_payment]}
        )
        response.raise_for_status()
        
        return response.json()


# ============================================================================
# API ROUTES
# ============================================================================

@invoicing_bp.route('/generate', methods=['POST'])
@require_auth
def generate_invoice():
    """Generate invoice for a booking"""
    
    data = request.json
    tenant_id = getattr(g, 'tenant_id', None)
    
    manager = InvoiceManager(tenant_id)
    
    try:
        invoice = manager.generate_invoice(
            booking_id=data['booking_id'],
            line_items=data.get('line_items'),
            notes=data.get('notes')
        )
        
        return jsonify(invoice), 201
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400


@invoicing_bp.route('/send/<invoice_id>', methods=['POST'])
@require_auth
def send_invoice(invoice_id):
    """Send invoice to customer"""
    
    tenant_id = getattr(g, 'tenant_id', None)
    manager = InvoiceManager(tenant_id)
    
    try:
        result = manager.send_invoice(invoice_id)
        return jsonify(result), 200
    except ValueError as e:
        return jsonify({'error': str(e)}), 404


@invoicing_bp.route('/payment', methods=['POST'])
@require_auth
def record_payment():
    """Record payment against invoice"""
    
    data = request.json
    tenant_id = getattr(g, 'tenant_id', None)
    
    manager = InvoiceManager(tenant_id)
    
    try:
        payment = manager.record_payment(
            invoice_id=data['invoice_id'],
            amount=data['amount'],
            payment_method=data['payment_method'],
            transaction_id=data.get('transaction_id'),
            notes=data.get('notes')
        )
        
        return jsonify(payment), 201
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400


@invoicing_bp.route('/reminder/<invoice_id>', methods=['POST'])
@require_auth
def send_reminder(invoice_id):
    """Send payment reminder"""
    
    tenant_id = getattr(g, 'tenant_id', None)
    manager = InvoiceManager(tenant_id)
    
    try:
        result = manager.send_payment_reminder(invoice_id)
        return jsonify(result), 200
    except ValueError as e:
        return jsonify({'error': str(e)}), 404


@invoicing_bp.route('/overdue', methods=['GET'])
@require_admin
def check_overdue():
    """Check and mark overdue invoices (admin only)"""
    
    tenant_id = getattr(g, 'tenant_id', None)
    manager = InvoiceManager(tenant_id)
    
    overdue = manager.check_overdue_invoices()
    
    return jsonify({'overdue_invoices': overdue, 'count': len(overdue)}), 200


@invoicing_bp.route('/<invoice_id>', methods=['GET'])
@require_auth
def get_invoice(invoice_id):
    """Get invoice details"""
    
    invoice = db.invoices.find_one({'invoice_id': invoice_id})
    
    if not invoice:
        return jsonify({'error': 'Invoice not found'}), 404
    
    # Verify access
    user_id = g.user_id
    if invoice['customer_id'] != user_id and invoice['provider_id'] != user_id and not (getattr(g, 'role', None) == 'admin'):
        return jsonify({'error': 'Unauthorized'}), 403
    
    return jsonify(invoice), 200


@invoicing_bp.route('/list', methods=['GET'])
@require_auth
def list_invoices():
    """List invoices for user"""
    
    user_id = g.user_id
    is_provider = bool(getattr(g, 'provider_id', None))
    
    if is_provider:
        invoices = list(db.invoices.find({'provider_id': user_id}))
    else:
        invoices = list(db.invoices.find({'customer_id': user_id}))
    
    return jsonify({'invoices': invoices, 'count': len(invoices)}), 200


@invoicing_bp.route('/config', methods=['GET'])
@require_admin
def get_config():
    """Get invoicing configuration (admin only)"""
    
    tenant_id = getattr(g, 'tenant_id', None)
    manager = InvoiceManager(tenant_id)
    
    return jsonify(manager.config), 200


@invoicing_bp.route('/config', methods=['PUT'])
@require_admin
def update_config():
    """Update invoicing configuration (admin only)"""
    
    tenant_id = getattr(g, 'tenant_id', None)
    config = request.json
    
    db.tenants.update_one(
        {'tenant_id': tenant_id},
        {'$set': {'invoicing_config': config}},
        upsert=True
    )
    
    return jsonify({'success': True, 'config': config}), 200


@invoicing_bp.route('/<invoice_id>/pdf', methods=['GET'])
@require_auth
def download_invoice_pdf(invoice_id):
    """
    GET /api/v1/invoicing/<invoice_id>/pdf
    Stream invoice as a PDF download.
    Customers can download their own invoices; admins can download any.
    """
    invoice = db.invoices.find_one({'invoice_id': invoice_id})
    if not invoice:
        return jsonify({'error': 'Invoice not found'}), 404

    # Authorization: customer owns it or admin
    user_id = str(getattr(g, 'user_id', '') or '')
    is_admin = getattr(g, 'role', None) in ('admin', 'super_admin')
    if not is_admin and str(invoice.get('customer_id', '')) != user_id:
        return jsonify({'error': 'Not authorized'}), 403

    try:
        from backend.utils.pdf_generator import generate_invoice_pdf
        from flask import Response

        # Normalise ObjectId / datetime fields
        inv_dict = {
            'invoice_number':     invoice.get('invoice_number', str(invoice_id)),
            'issue_date':         str(invoice.get('issue_date', ''))[:10],
            'due_date':           str(invoice.get('due_date',   ''))[:10],
            'status':             invoice.get('status', 'sent'),
            'customer_name':      invoice.get('customer_name',  ''),
            'customer_email':     invoice.get('customer_email', ''),
            'customer_address':   invoice.get('customer_address', ''),
            'currency':           invoice.get('currency', 'PHP'),
            'subtotal':           float(invoice.get('subtotal',       0)),
            'tax_total':          float(invoice.get('tax_total',      0)),
            'discount_total':     float(invoice.get('discount_total', 0)),
            'total':              float(invoice.get('total',          0)),
            'amount_paid':        float(invoice.get('amount_paid',    0)),
            'line_items':         invoice.get('line_items', []),
            'notes':              invoice.get('notes', ''),
            'payment_instructions': invoice.get('payment_instructions', ''),
            'booking_id':         str(invoice.get('booking_id', '')),
        }

        pdf_bytes = generate_invoice_pdf(inv_dict)
        filename  = f"SwiftFix_{inv_dict['invoice_number']}.pdf"

        return Response(
            pdf_bytes,
            mimetype='application/pdf',
            headers={
                'Content-Disposition': f'attachment; filename="{filename}"',
                'Content-Length': str(len(pdf_bytes)),
            },
        )
    except ImportError:
        return jsonify({
            'error': 'PDF generation not available',
            'hint':  'Install reportlab: pip install reportlab',
        }), 503
    except Exception as exc:
        logger.error('PDF generation failed for invoice %s: %s', invoice_id, exc)
        return jsonify({'error': 'PDF generation failed'}), 500
