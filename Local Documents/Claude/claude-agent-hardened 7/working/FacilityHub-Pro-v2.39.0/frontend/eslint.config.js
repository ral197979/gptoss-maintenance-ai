// FacilityHub Pro — Frontend ESLint Configuration
// Targets React 18 with JSX, hooks rules, and a11y basics
import js from '@eslint/js';
import reactPlugin from 'eslint-plugin-react';

export default [
  js.configs.recommended,
  {
    // ── File scope ───────────────────────────────────────────
    files: ['src/**/*.{js,jsx}'],
    ignores: ['src/__tests__/**', 'dist/**', 'node_modules/**', 'coverage/**'],

    plugins: {
      react: reactPlugin,
    },

    languageOptions: {
      ecmaVersion: 2022,
      sourceType:  'module',
      parserOptions: {
        ecmaFeatures: { jsx: true },
      },
      globals: {
        // Browser globals
        window:       'readonly',
        document:     'readonly',
        navigator:    'readonly',
        localStorage: 'readonly',
        sessionStorage: 'readonly',
        fetch:        'readonly',
        console:      'readonly',
        setTimeout:   'readonly',
        clearTimeout: 'readonly',
        setInterval:  'readonly',
        clearInterval:'readonly',
        Promise:      'readonly',
        URL:          'readonly',
        URLSearchParams: 'readonly',
        CustomEvent:  'readonly',
        Event:        'readonly',
        FormData:     'readonly',
        Blob:         'readonly',
        File:         'readonly',
        FileReader:   'readonly',
        AbortController: 'readonly',
        // Vite build-time defines
        __APP_VERSION__: 'readonly',
        // React (imported, but globals avoids no-undef for JSX transform)
        React:        'readonly',
      },
    },

    settings: {
      react: { version: '18' },
    },

    rules: {
      // ── React JSX awareness ─────────────────────────────────
      'react/jsx-uses-react': 'error',
      'react/jsx-uses-vars': 'error',

      // ── Code quality ──────────────────────────────────────
      'no-unused-vars':    ['warn', { argsIgnorePattern: '^_', varsIgnorePattern: '^_' }],
      'no-console':        ['warn', { allow: ['warn', 'error'] }],
      'no-debugger':       'error',
      'no-undef':          'error',
      'no-var':            'error',
      'prefer-const':      'warn',
      'no-duplicate-case': 'error',
      'no-unreachable':    'error',
      'eqeqeq':            ['error', 'always', { null: 'ignore' }],

      // ── React rules (manual -- without full plugin config) ──
      'no-self-compare': 'error',

      // ── Import hygiene ────────────────────────────────────
      'no-duplicate-imports': 'error',
    },
  },
  {
    // ── Relax rules for test files ───────────────────────────
    files: ['src/__tests__/**/*.{js,jsx}'],
    plugins: {
      react: reactPlugin,
    },
    languageOptions: {
      parserOptions: {
        ecmaFeatures: { jsx: true },
      },
      globals: {
        // Test framework globals
        describe:   'readonly',
        it:         'readonly',
        test:       'readonly',
        expect:     'readonly',
        beforeAll:  'readonly',
        afterAll:   'readonly',
        beforeEach: 'readonly',
        afterEach:  'readonly',
        vi:         'readonly',
        // Browser globals (used in tests)
        window:     'readonly',
        document:   'readonly',
        navigator:  'readonly',
        console:    'readonly',
        global:     'readonly',
        URL:        'readonly',
        Blob:       'readonly',
      },
    },
    rules: {
      'react/jsx-uses-react': 'error',
      'react/jsx-uses-vars': 'error',
      'no-console':     'off',
      'no-unused-vars': 'off',
    },
  },
];
