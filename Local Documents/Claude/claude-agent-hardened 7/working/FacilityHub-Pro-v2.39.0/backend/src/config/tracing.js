/**
 * OpenTelemetry SDK initialisation
 *
 * Must be required FIRST in server.js (before any other imports)
 * so instrumentation patches load before the libraries they instrument.
 *
 * Exports traces to an OTLP-compatible collector (Jaeger, Grafana Tempo,
 * Datadog, Honeycomb, etc.) via OTEL_EXPORTER_OTLP_ENDPOINT env var.
 *
 * Environment variables:
 *   OTEL_EXPORTER_OTLP_ENDPOINT  — collector URL (default: http://otel-collector:4318)
 *   OTEL_SERVICE_NAME            — service name tag (default: facilityhub-api)
 *   OTEL_ENABLED                 — set to 'false' to disable (default: true in production)
 */
const { NodeSDK }        = require('@opentelemetry/sdk-node');
const { getNodeAutoInstrumentations } = require('@opentelemetry/auto-instrumentations-node');
const { OTLPTraceExporter }   = require('@opentelemetry/exporter-trace-otlp-http');
const { OTLPMetricExporter }  = require('@opentelemetry/exporter-metrics-otlp-http');
const { PeriodicExportingMetricReader } = require('@opentelemetry/sdk-metrics');
const { Resource }       = require('@opentelemetry/resources');
const { SEMRESATTRS_SERVICE_NAME, SEMRESATTRS_SERVICE_VERSION } =
  require('@opentelemetry/semantic-conventions');

const { version } = require('../../package.json');

const ENABLED  = process.env.OTEL_ENABLED !== 'false' &&
                 process.env.NODE_ENV !== 'test';
const ENDPOINT = process.env.OTEL_EXPORTER_OTLP_ENDPOINT || 'http://otel-collector:4318';
const SVC_NAME = process.env.OTEL_SERVICE_NAME || 'facilityhub-api';

let sdk = null;

const initTracing = () => {
  if (!ENABLED) {
    return;
  }

  sdk = new NodeSDK({
    resource: new Resource({
      [SEMRESATTRS_SERVICE_NAME]:    SVC_NAME,
      [SEMRESATTRS_SERVICE_VERSION]: version,
    }),
    traceExporter: new OTLPTraceExporter({
      url: `${ENDPOINT}/v1/traces`,
    }),
    metricReader: new PeriodicExportingMetricReader({
      exporter: new OTLPMetricExporter({
        url: `${ENDPOINT}/v1/metrics`,
      }),
      exportIntervalMillis: 30_000,
    }),
    instrumentations: [
      getNodeAutoInstrumentations({
        '@opentelemetry/instrumentation-fs': { enabled: false }, // too noisy
        '@opentelemetry/instrumentation-http': {
          ignoreIncomingRequestHook: (req) =>
            req.url === '/health' || req.url === '/metrics',
        },
      }),
    ],
  });

  sdk.start();

  process.on('SIGTERM', async () => {
    await sdk.shutdown().catch(() => {});
  });
};

module.exports = { initTracing };
