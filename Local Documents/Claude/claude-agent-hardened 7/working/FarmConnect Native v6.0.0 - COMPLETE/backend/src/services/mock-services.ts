/**
 * FarmConnect - Mock Services
 * Simulates external services for development and demo
 */

import { Router } from 'express';

const router = Router();

// ====================================
// PAYMENT MOCK SERVICE
// ====================================

interface MockPaymentRequest {
  method: string;
  amount: number;
  currency: string;
  description: string;
  customer: any;
}

class MockPaymentService {
  createPayment(data: MockPaymentRequest) {
    console.log('💳 [MOCK] Processing payment:', data);
    
    const paymentId = `mock_pay_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    
    // Simulate payment success (90% success rate)
    const success = Math.random() > 0.1;
    
    return {
      id: paymentId,
      status: success ? 'succeeded' : 'failed',
      amount: data.amount,
      currency: data.currency,
      method: data.method,
      checkoutUrl: `http://localhost:3000/mock-checkout/${paymentId}`,
      created: new Date().toISOString(),
      mock: true
    };
  }

  verifyPayment(paymentId: string) {
    console.log('✅ [MOCK] Verifying payment:', paymentId);
    return {
      id: paymentId,
      status: 'succeeded',
      verified: true,
      mock: true
    };
  }

  refundPayment(paymentId: string, amount: number) {
    console.log('💰 [MOCK] Refunding payment:', paymentId, amount);
    return {
      id: `mock_refund_${Date.now()}`,
      paymentId,
      amount,
      status: 'succeeded',
      mock: true
    };
  }
}

export const mockPaymentService = new MockPaymentService();

// ====================================
// EMAIL MOCK SERVICE
// ====================================

class MockEmailService {
  async sendEmail(to: string, subject: string, body: string) {
    console.log('📧 [MOCK] Sending email:');
    console.log(`   To: ${to}`);
    console.log(`   Subject: ${subject}`);
    console.log(`   Body: ${body.substring(0, 100)}...`);
    
    return {
      messageId: `mock_email_${Date.now()}`,
      status: 'sent',
      to,
      subject,
      sentAt: new Date().toISOString(),
      mock: true
    };
  }

  async sendTemplateEmail(to: string, template: string, data: any) {
    console.log(`📧 [MOCK] Sending template email: ${template} to ${to}`);
    return this.sendEmail(to, `Template: ${template}`, JSON.stringify(data));
  }
}

export const mockEmailService = new MockEmailService();

// ====================================
// SMS MOCK SERVICE
// ====================================

class MockSMSService {
  async sendSMS(to: string, message: string) {
    console.log('📱 [MOCK] Sending SMS:');
    console.log(`   To: ${to}`);
    console.log(`   Message: ${message}`);
    
    return {
      messageId: `mock_sms_${Date.now()}`,
      status: 'sent',
      to,
      sentAt: new Date().toISOString(),
      mock: true
    };
  }

  async sendWhatsApp(to: string, message: string) {
    console.log('💬 [MOCK] Sending WhatsApp:');
    console.log(`   To: ${to}`);
    console.log(`   Message: ${message}`);
    
    return {
      messageId: `mock_wa_${Date.now()}`,
      status: 'sent',
      to,
      sentAt: new Date().toISOString(),
      mock: true
    };
  }
}

export const mockSMSService = new MockSMSService();

// ====================================
// WEATHER MOCK SERVICE
// ====================================

class MockWeatherService {
  async getCurrentWeather(lat: number, lon: number) {
    console.log(`🌤️ [MOCK] Getting weather for ${lat}, ${lon}`);
    
    const conditions = ['Clear', 'Cloudy', 'Rainy', 'Sunny', 'Partly Cloudy'];
    const temp = 15 + Math.random() * 20;
    
    return {
      temperature: Math.round(temp),
      humidity: Math.round(50 + Math.random() * 40),
      condition: conditions[Math.floor(Math.random() * conditions.length)],
      windSpeed: Math.round(Math.random() * 30),
      rainfall: Math.round(Math.random() * 50),
      forecast: [
        { day: 'Today', temp: Math.round(temp), condition: 'Sunny' },
        { day: 'Tomorrow', temp: Math.round(temp + 2), condition: 'Cloudy' },
        { day: 'Day 3', temp: Math.round(temp - 1), condition: 'Rainy' }
      ],
      mock: true
    };
  }

  async getForecast(lat: number, lon: number, days: number = 7) {
    console.log(`🌤️ [MOCK] Getting ${days}-day forecast for ${lat}, ${lon}`);
    
    const forecast = [];
    for (let i = 0; i < days; i++) {
      forecast.push({
        date: new Date(Date.now() + i * 24 * 60 * 60 * 1000).toISOString(),
        tempHigh: Math.round(20 + Math.random() * 15),
        tempLow: Math.round(10 + Math.random() * 10),
        rainfall: Math.round(Math.random() * 30),
        condition: ['Sunny', 'Cloudy', 'Rainy'][Math.floor(Math.random() * 3)]
      });
    }
    
    return { forecast, mock: true };
  }
}

export const mockWeatherService = new MockWeatherService();

// ====================================
// STORAGE MOCK SERVICE (S3)
// ====================================

class MockStorageService {
  async uploadFile(file: any, folder: string = 'uploads') {
    console.log(`📤 [MOCK] Uploading file to ${folder}:`, file.originalname || file.name);
    
    const fileId = `mock_file_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
    const url = `http://localhost:4000/mock-storage/${folder}/${fileId}`;
    
    return {
      fileId,
      url,
      filename: file.originalname || file.name,
      size: file.size,
      uploadedAt: new Date().toISOString(),
      mock: true
    };
  }

  async deleteFile(fileId: string) {
    console.log(`🗑️ [MOCK] Deleting file:`, fileId);
    return { deleted: true, fileId, mock: true };
  }

  async getSignedUrl(fileId: string, expiresIn: number = 3600) {
    console.log(`🔗 [MOCK] Getting signed URL for:`, fileId);
    return {
      url: `http://localhost:4000/mock-storage/${fileId}?expires=${Date.now() + expiresIn * 1000}`,
      expiresIn,
      mock: true
    };
  }
}

export const mockStorageService = new MockStorageService();

// ====================================
// PUSH NOTIFICATION MOCK SERVICE
// ====================================

class MockPushService {
  async sendPushNotification(deviceToken: string, title: string, body: string, data?: any) {
    console.log('🔔 [MOCK] Sending push notification:');
    console.log(`   Device: ${deviceToken}`);
    console.log(`   Title: ${title}`);
    console.log(`   Body: ${body}`);
    
    return {
      notificationId: `mock_notif_${Date.now()}`,
      status: 'sent',
      deviceToken,
      sentAt: new Date().toISOString(),
      mock: true
    };
  }

  async sendToTopic(topic: string, title: string, body: string) {
    console.log(`🔔 [MOCK] Sending notification to topic: ${topic}`);
    return {
      notificationId: `mock_topic_${Date.now()}`,
      status: 'sent',
      topic,
      sentAt: new Date().toISOString(),
      mock: true
    };
  }
}

export const mockPushService = new MockPushService();

// ====================================
// BLOCKCHAIN MOCK SERVICE
// ====================================

class MockBlockchainService {
  async deployContract(contractCode: string) {
    console.log('⛓️ [MOCK] Deploying smart contract...');
    
    const contractAddress = `0x${Math.random().toString(16).substr(2, 40)}`;
    
    return {
      contractAddress,
      transactionHash: `0x${Math.random().toString(16).substr(2, 64)}`,
      status: 'deployed',
      network: 'mock-testnet',
      gasUsed: Math.floor(Math.random() * 1000000),
      mock: true
    };
  }

  async executeTransaction(contractAddress: string, method: string, params: any[]) {
    console.log(`⛓️ [MOCK] Executing ${method} on ${contractAddress}`);
    
    return {
      transactionHash: `0x${Math.random().toString(16).substr(2, 64)}`,
      status: 'confirmed',
      blockNumber: Math.floor(Math.random() * 1000000),
      gasUsed: Math.floor(Math.random() * 100000),
      mock: true
    };
  }

  async getBalance(address: string) {
    console.log(`⛓️ [MOCK] Getting balance for ${address}`);
    return {
      address,
      balance: (Math.random() * 10).toFixed(4),
      currency: 'MOCK-ETH',
      mock: true
    };
  }
}

export const mockBlockchainService = new MockBlockchainService();

// ====================================
// IOT/MQTT MOCK SERVICE
// ====================================

class MockIoTService {
  private sensors = new Map<string, any>();

  registerSensor(sensorId: string, type: string, location: string) {
    console.log(`🌡️ [MOCK] Registering IoT sensor: ${sensorId} (${type})`);
    
    this.sensors.set(sensorId, {
      id: sensorId,
      type,
      location,
      status: 'active',
      lastReading: null,
      registeredAt: new Date().toISOString()
    });
    
    return this.sensors.get(sensorId);
  }

  getSensorReading(sensorId: string) {
    console.log(`📊 [MOCK] Getting sensor reading: ${sensorId}`);
    
    const sensor = this.sensors.get(sensorId);
    if (!sensor) {
      return null;
    }

    let reading: any = {
      sensorId,
      timestamp: new Date().toISOString(),
      mock: true
    };

    switch (sensor.type) {
      case 'temperature':
        reading.value = 15 + Math.random() * 20;
        reading.unit = '°C';
        break;
      case 'humidity':
        reading.value = 40 + Math.random() * 40;
        reading.unit = '%';
        break;
      case 'soil-moisture':
        reading.value = 20 + Math.random() * 60;
        reading.unit = '%';
        break;
      case 'ph-level':
        reading.value = 5.5 + Math.random() * 2;
        reading.unit = 'pH';
        break;
      default:
        reading.value = Math.random() * 100;
        reading.unit = 'units';
    }

    sensor.lastReading = reading;
    return reading;
  }

  getAllSensorReadings() {
    console.log('📊 [MOCK] Getting all sensor readings');
    const readings: any[] = [];
    
    this.sensors.forEach((sensor) => {
      readings.push(this.getSensorReading(sensor.id));
    });
    
    return readings;
  }
}

export const mockIoTService = new MockIoTService();

// ====================================
// AI/ML MOCK SERVICE
// ====================================

class MockAIService {
  async generateResponse(prompt: string, context?: string) {
    console.log('🤖 [MOCK] Generating AI response for prompt:', prompt.substring(0, 50));
    
    const responses = [
      "Based on the agricultural data, I recommend planting in the next 2 weeks.",
      "The weather conditions are favorable for harvesting in the coming days.",
      "Your crop yield is projected to be above average this season.",
      "Consider adjusting irrigation based on recent rainfall patterns.",
      "The soil pH levels suggest adding lime to optimize crop growth."
    ];
    
    return {
      response: responses[Math.floor(Math.random() * responses.length)],
      confidence: 0.8 + Math.random() * 0.2,
      model: 'mock-gpt-4',
      tokensUsed: Math.floor(50 + Math.random() * 150),
      mock: true
    };
  }

  async analyzeImage(imageUrl: string, task: string) {
    console.log(`🖼️ [MOCK] Analyzing image for: ${task}`);
    
    const results: any = {
      task,
      imageUrl,
      mock: true
    };

    switch (task) {
      case 'pest-detection':
        results.detected = Math.random() > 0.5;
        results.pestType = ['Aphids', 'Beetles', 'Caterpillars'][Math.floor(Math.random() * 3)];
        results.confidence = 0.85;
        break;
      case 'crop-health':
        results.health = ['Healthy', 'Stressed', 'Diseased'][Math.floor(Math.random() * 3)];
        results.confidence = 0.90;
        break;
      case 'yield-estimation':
        results.estimatedYield = Math.floor(3000 + Math.random() * 5000);
        results.unit = 'kg/hectare';
        results.confidence = 0.78;
        break;
    }

    return results;
  }
}

export const mockAIService = new MockAIService();

// ====================================
// EXPRESS ROUTES FOR MOCK SERVICES
// ====================================

// Payment routes
router.post('/mock/payment/create', (req, res) => {
  const result = mockPaymentService.createPayment(req.body);
  res.json(result);
});

router.get('/mock/payment/:id/verify', (req, res) => {
  const result = mockPaymentService.verifyPayment(req.params.id);
  res.json(result);
});

// Email routes
router.post('/mock/email/send', async (req, res) => {
  const { to, subject, body } = req.body;
  const result = await mockEmailService.sendEmail(to, subject, body);
  res.json(result);
});

// SMS routes
router.post('/mock/sms/send', async (req, res) => {
  const { to, message } = req.body;
  const result = await mockSMSService.sendSMS(to, message);
  res.json(result);
});

// Weather routes
router.get('/mock/weather/current', async (req, res) => {
  const { lat, lon } = req.query;
  const result = await mockWeatherService.getCurrentWeather(
    parseFloat(lat as string),
    parseFloat(lon as string)
  );
  res.json(result);
});

// Storage routes
router.post('/mock/storage/upload', async (req, res) => {
  const result = await mockStorageService.uploadFile(req.body.file, req.body.folder);
  res.json(result);
});

// IoT routes
router.post('/mock/iot/sensor/register', (req, res) => {
  const { sensorId, type, location } = req.body;
  const result = mockIoTService.registerSensor(sensorId, type, location);
  res.json(result);
});

router.get('/mock/iot/sensor/:id/reading', (req, res) => {
  const result = mockIoTService.getSensorReading(req.params.id);
  res.json(result || { error: 'Sensor not found' });
});

router.get('/mock/iot/sensors/readings', (req, res) => {
  const result = mockIoTService.getAllSensorReadings();
  res.json(result);
});

// AI routes
router.post('/mock/ai/generate', async (req, res) => {
  const { prompt, context } = req.body;
  const result = await mockAIService.generateResponse(prompt, context);
  res.json(result);
});

router.post('/mock/ai/image-analysis', async (req, res) => {
  const { imageUrl, task } = req.body;
  const result = await mockAIService.analyzeImage(imageUrl, task);
  res.json(result);
});

// Blockchain routes
router.post('/mock/blockchain/deploy', async (req, res) => {
  const result = await mockBlockchainService.deployContract(req.body.contractCode);
  res.json(result);
});

router.get('/mock/blockchain/balance/:address', async (req, res) => {
  const result = await mockBlockchainService.getBalance(req.params.address);
  res.json(result);
});

// Health check
router.get('/mock/health', (req, res) => {
  res.json({
    status: 'healthy',
    services: {
      payment: 'active',
      email: 'active',
      sms: 'active',
      weather: 'active',
      storage: 'active',
      iot: 'active',
      ai: 'active',
      blockchain: 'active'
    },
    mock: true,
    message: 'All mock services are operational'
  });
});

export default router;
export {
  mockPaymentService,
  mockEmailService,
  mockSMSService,
  mockWeatherService,
  mockStorageService,
  mockPushService,
  mockBlockchainService,
  mockIoTService,
  mockAIService
};
