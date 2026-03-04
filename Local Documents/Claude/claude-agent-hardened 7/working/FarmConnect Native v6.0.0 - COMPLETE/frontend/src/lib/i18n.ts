// i18n Configuration for FarmConnect
export const supportedLanguages = ['en', 'es', 'fr', 'zh', 'hi', 'ar', 'pt', 'tl'] as const;
export type Language = typeof supportedLanguages[number];

export const translations: Record<Language, Record<string, string>> = {
  en: {
    // Common
    'common.welcome': 'Welcome to FarmConnect',
    'common.loading': 'Loading...',
    'common.error': 'An error occurred',
    'common.success': 'Success!',
    'common.save': 'Save',
    'common.cancel': 'Cancel',
    'common.delete': 'Delete',
    'common.edit': 'Edit',
    'common.search': 'Search',
    'common.filter': 'Filter',
    'common.sort': 'Sort',
    'common.submit': 'Submit',
    'common.back': 'Back',
    'common.next': 'Next',
    'common.previous': 'Previous',
    'common.confirm': 'Confirm',
    'common.close': 'Close',
    
    // Auth
    'auth.login': 'Log In',
    'auth.logout': 'Log Out',
    'auth.register': 'Sign Up',
    'auth.email': 'Email',
    'auth.password': 'Password',
    'auth.confirmPassword': 'Confirm Password',
    'auth.forgotPassword': 'Forgot Password?',
    'auth.rememberMe': 'Remember Me',
    'auth.dontHaveAccount': "Don't have an account?",
    'auth.alreadyHaveAccount': 'Already have an account?',
    
    // Products
    'products.title': 'Products',
    'products.addToCart': 'Add to Cart',
    'products.viewDetails': 'View Details',
    'products.inStock': 'In Stock',
    'products.outOfStock': 'Out of Stock',
    'products.price': 'Price',
    'products.category': 'Category',
    
    // Cart
    'cart.title': 'Shopping Cart',
    'cart.empty': 'Your cart is empty',
    'cart.subtotal': 'Subtotal',
    'cart.tax': 'Tax',
    'cart.shipping': 'Shipping',
    'cart.total': 'Total',
    'cart.checkout': 'Proceed to Checkout',
    'cart.remove': 'Remove',
    'cart.updateQuantity': 'Update Quantity',
    
    // Checkout
    'checkout.title': 'Checkout',
    'checkout.shippingAddress': 'Shipping Address',
    'checkout.paymentMethod': 'Payment Method',
    'checkout.placeOrder': 'Place Order',
    'checkout.orderSummary': 'Order Summary',
    
    // Orders
    'orders.title': 'My Orders',
    'orders.orderNumber': 'Order #',
    'orders.date': 'Date',
    'orders.status': 'Status',
    'orders.total': 'Total',
    'orders.viewDetails': 'View Details',
    'orders.trackShipment': 'Track Shipment',
    
    // Fintech
    'fintech.creditScore': 'Credit Score',
    'fintech.applyForLoan': 'Apply for Loan',
    'fintech.getInsurance': 'Get Insurance Quote',
    'fintech.loanAmount': 'Loan Amount',
    'fintech.interestRate': 'Interest Rate',
    'fintech.repaymentPeriod': 'Repayment Period',
    
    // Profile
    'profile.title': 'My Profile',
    'profile.editProfile': 'Edit Profile',
    'profile.changePassword': 'Change Password',
    'profile.accountSettings': 'Account Settings',
    'profile.notifications': 'Notifications',
    'profile.language': 'Language',
    'profile.currency': 'Currency'
  },
  
  es: {
    'common.welcome': 'Bienvenido a FarmConnect',
    'common.loading': 'Cargando...',
    'common.error': 'Ocurrió un error',
    'common.success': '¡Éxito!',
    'common.save': 'Guardar',
    'common.cancel': 'Cancelar',
    'common.delete': 'Eliminar',
    'common.edit': 'Editar',
    'common.search': 'Buscar',
    'common.filter': 'Filtrar',
    'common.sort': 'Ordenar',
    'common.submit': 'Enviar',
    'common.back': 'Atrás',
    'common.next': 'Siguiente',
    'common.previous': 'Anterior',
    'common.confirm': 'Confirmar',
    'common.close': 'Cerrar',
    
    'auth.login': 'Iniciar Sesión',
    'auth.logout': 'Cerrar Sesión',
    'auth.register': 'Registrarse',
    'auth.email': 'Correo Electrónico',
    'auth.password': 'Contraseña',
    'auth.confirmPassword': 'Confirmar Contraseña',
    'auth.forgotPassword': '¿Olvidaste tu contraseña?',
    
    'products.title': 'Productos',
    'products.addToCart': 'Añadir al Carrito',
    'products.viewDetails': 'Ver Detalles',
    'products.inStock': 'En Stock',
    'products.outOfStock': 'Agotado',
    'products.price': 'Precio',
    'products.category': 'Categoría',
    
    'cart.title': 'Carrito de Compras',
    'cart.empty': 'Tu carrito está vacío',
    'cart.subtotal': 'Subtotal',
    'cart.tax': 'Impuesto',
    'cart.shipping': 'Envío',
    'cart.total': 'Total',
    'cart.checkout': 'Proceder al Pago',
    
    'orders.title': 'Mis Pedidos',
    'orders.orderNumber': 'Pedido #',
    'orders.date': 'Fecha',
    'orders.status': 'Estado',
    'orders.total': 'Total',
    
    'fintech.creditScore': 'Puntuación de Crédito',
    'fintech.applyForLoan': 'Solicitar Préstamo',
    'fintech.getInsurance': 'Obtener Cotización de Seguro',
    'fintech.loanAmount': 'Monto del Préstamo',
    'fintech.interestRate': 'Tasa de Interés',
    
    'profile.title': 'Mi Perfil',
    'profile.editProfile': 'Editar Perfil',
    'profile.changePassword': 'Cambiar Contraseña',
    'profile.language': 'Idioma',
    'profile.currency': 'Moneda'
  },
  
  fr: {
    'common.welcome': 'Bienvenue sur FarmConnect',
    'common.loading': 'Chargement...',
    'common.error': 'Une erreur est survenue',
    'common.success': 'Succès!',
    'common.save': 'Enregistrer',
    'common.cancel': 'Annuler',
    'common.delete': 'Supprimer',
    'common.edit': 'Modifier',
    'common.search': 'Rechercher',
    
    'auth.login': 'Se Connecter',
    'auth.logout': 'Se Déconnecter',
    'auth.register': "S'inscrire",
    'auth.email': 'Email',
    'auth.password': 'Mot de Passe',
    
    'products.title': 'Produits',
    'products.addToCart': 'Ajouter au Panier',
    'products.viewDetails': 'Voir les Détails',
    'products.inStock': 'En Stock',
    'products.outOfStock': 'Épuisé',
    
    'cart.title': 'Panier',
    'cart.empty': 'Votre panier est vide',
    'cart.checkout': 'Passer à la Caisse'
  },
  
  zh: {
    'common.welcome': '欢迎来到FarmConnect',
    'common.loading': '加载中...',
    'common.error': '发生错误',
    'common.success': '成功！',
    'common.save': '保存',
    'common.cancel': '取消',
    'common.search': '搜索',
    
    'auth.login': '登录',
    'auth.logout': '登出',
    'auth.register': '注册',
    'auth.email': '电子邮件',
    'auth.password': '密码',
    
    'products.title': '产品',
    'products.addToCart': '添加到购物车',
    'products.inStock': '有货',
    'products.outOfStock': '缺货',
    
    'cart.title': '购物车',
    'cart.empty': '您的购物车是空的',
    'cart.checkout': '结账'
  },
  
  hi: {
    'common.welcome': 'FarmConnect में आपका स्वागत है',
    'common.loading': 'लोड हो रहा है...',
    'common.error': 'एक त्रुटि हुई',
    'common.success': 'सफलता!',
    'common.save': 'सहेजें',
    'common.cancel': 'रद्द करें',
    'common.search': 'खोजें',
    
    'auth.login': 'लॉग इन करें',
    'auth.logout': 'लॉग आउट',
    'auth.register': 'साइन अप करें',
    'auth.email': 'ईमेल',
    'auth.password': 'पासवर्ड',
    
    'products.title': 'उत्पाद',
    'products.addToCart': 'कार्ट में जोड़ें',
    'products.inStock': 'स्टॉक में',
    'products.outOfStock': 'स्टॉक में नहीं',
    
    'cart.title': 'शॉपिंग कार्ट',
    'cart.empty': 'आपकी कार्ट खाली है',
    'cart.checkout': 'चेकआउट करें'
  },
  
  ar: {
    'common.welcome': 'مرحبا بك في FarmConnect',
    'common.loading': 'جار التحميل...',
    'common.error': 'حدث خطأ',
    'common.success': 'نجاح!',
    'common.save': 'حفظ',
    'common.cancel': 'إلغاء',
    'common.search': 'بحث',
    
    'auth.login': 'تسجيل الدخول',
    'auth.logout': 'تسجيل الخروج',
    'auth.register': 'التسجيل',
    'auth.email': 'البريد الإلكتروني',
    'auth.password': 'كلمة المرور',
    
    'products.title': 'المنتجات',
    'products.addToCart': 'أضف إلى السلة',
    'products.inStock': 'متوفر',
    'products.outOfStock': 'غير متوفر',
    
    'cart.title': 'عربة التسوق',
    'cart.empty': 'عربة التسوق فارغة',
    'cart.checkout': 'إتمام الشراء'
  },
  
  pt: {
    'common.welcome': 'Bem-vindo ao FarmConnect',
    'common.loading': 'Carregando...',
    'common.error': 'Ocorreu um erro',
    'common.success': 'Sucesso!',
    'common.save': 'Salvar',
    'common.cancel': 'Cancelar',
    'common.search': 'Pesquisar',
    
    'auth.login': 'Entrar',
    'auth.logout': 'Sair',
    'auth.register': 'Registrar',
    'auth.email': 'E-mail',
    'auth.password': 'Senha',
    
    'products.title': 'Produtos',
    'products.addToCart': 'Adicionar ao Carrinho',
    'products.inStock': 'Em Estoque',
    'products.outOfStock': 'Fora de Estoque',
    
    'cart.title': 'Carrinho de Compras',
    'cart.empty': 'Seu carrinho está vazio',
    'cart.checkout': 'Finalizar Compra'
  },
  
  tl: {
    'common.welcome': 'Maligayang pagdating sa FarmConnect',
    'common.loading': 'Naglo-load...',
    'common.error': 'May naganap na error',
    'common.success': 'Tagumpay!',
    'common.save': 'I-save',
    'common.cancel': 'Kanselahin',
    'common.search': 'Maghanap',
    
    'auth.login': 'Mag-login',
    'auth.logout': 'Mag-logout',
    'auth.register': 'Mag-sign Up',
    'auth.email': 'Email',
    'auth.password': 'Password',
    
    'products.title': 'Mga Produkto',
    'products.addToCart': 'Idagdag sa Cart',
    'products.inStock': 'May Stock',
    'products.outOfStock': 'Walang Stock',
    
    'cart.title': 'Shopping Cart',
    'cart.empty': 'Walang laman ang iyong cart',
    'cart.checkout': 'Magbayad'
  }
};

// Translation hook for frontend
export function useTranslation(language: Language = 'en') {
  const t = (key: string): string => {
    return translations[language][key] || translations.en[key] || key;
  };

  return { t, language };
}

// Get browser language
export function getBrowserLanguage(): Language {
  const browserLang = typeof window !== 'undefined' 
    ? window.navigator.language.split('-')[0] 
    : 'en';
  
  return supportedLanguages.includes(browserLang as Language) 
    ? (browserLang as Language) 
    : 'en';
}

export default translations;
