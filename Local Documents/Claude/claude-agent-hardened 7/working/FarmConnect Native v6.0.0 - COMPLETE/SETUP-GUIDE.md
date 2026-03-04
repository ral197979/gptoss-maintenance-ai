# FarmConnect Native v6.0.0 - Complete Setup & Deployment Guide

**Version:** 6.0.0  
**Release Date:** October 16, 2025  
**Platform:** iOS & Android Native Apps  
**Technology:** Capacitor + Next.js

---

## 📋 TABLE OF CONTENTS

1. [Prerequisites](#prerequisites)
2. [Initial Setup](#initial-setup)
3. [iOS Setup](#ios-setup)
4. [Android Setup](#android-setup)
5. [Building for Production](#building-for-production)
6. [App Store Submission](#app-store-submission)
7. [Google Play Submission](#google-play-submission)
8. [Troubleshooting](#troubleshooting)

---

## 🔧 PREREQUISITES

### Required Software

#### macOS (for iOS development)
```bash
# Install Xcode from App Store (15.0+)
# Install Xcode Command Line Tools
xcode-select --install

# Install CocoaPods
sudo gem install cocoapods

# Install Node.js (18+)
brew install node

# Install Capacitor CLI
npm install -g @capacitor/cli
```

#### Windows/Linux (for Android development)
```bash
# Install Node.js (18+)
# Download from: https://nodejs.org/

# Install Android Studio
# Download from: https://developer.android.com/studio

# Install JDK 17
# Windows: Download from Oracle or use OpenJDK
# Linux: sudo apt install openjdk-17-jdk

# Install Capacitor CLI
npm install -g @capacitor/cli
```

### Developer Accounts

1. **Apple Developer Account** ($99/year)
   - Sign up: https://developer.apple.com/programs/
   - Required for iOS App Store distribution

2. **Google Play Developer Account** ($25 one-time)
   - Sign up: https://play.google.com/console/
   - Required for Android Play Store distribution

---

## 🚀 INITIAL SETUP

### Step 1: Install Dependencies

```bash
# Navigate to project directory
cd farmconnect-native-v6.0.0

# Install Node.js dependencies
npm install

# This installs:
# - Next.js and React
# - Capacitor core and CLI
# - All Capacitor plugins
# - Development dependencies
```

### Step 2: Configure Environment Variables

Create `.env.local` file:

```env
# API Configuration
NEXT_PUBLIC_API_URL=https://api.farmconnect.app
NEXT_PUBLIC_APP_URL=https://farmconnect.app

# Google Maps (for location features)
NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=your_google_maps_key

# Firebase (for push notifications)
NEXT_PUBLIC_FIREBASE_API_KEY=your_firebase_key
NEXT_PUBLIC_FIREBASE_AUTH_DOMAIN=your_project.firebaseapp.com
NEXT_PUBLIC_FIREBASE_PROJECT_ID=your_project_id
NEXT_PUBLIC_FIREBASE_STORAGE_BUCKET=your_project.appspot.com
NEXT_PUBLIC_FIREBASE_MESSAGING_SENDER_ID=your_sender_id
NEXT_PUBLIC_FIREBASE_APP_ID=your_app_id

# Analytics (optional)
NEXT_PUBLIC_ANALYTICS_ID=your_analytics_id
```

### Step 3: Build Web Assets

```bash
# Build the Next.js app for mobile
npm run build:mobile

# This creates static export in 'out' directory
# Capacitor will use these files
```

### Step 4: Initialize Capacitor (Already Done)

```bash
# Already configured, but if you need to re-initialize:
npx cap init "FarmConnect" "com.farmconnect.app"
```

---

## 📱 IOS SETUP

### Step 1: Add iOS Platform

```bash
# Add iOS platform
npx cap add ios

# Sync web assets to iOS
npx cap sync ios
```

### Step 2: Configure iOS Project

```bash
# Open Xcode
npx cap open ios
```

In Xcode:

1. **Select the "App" target**

2. **General Tab:**
   - Display Name: `FarmConnect`
   - Bundle Identifier: `com.farmconnect.app`
   - Version: `6.0.0`
   - Build: `1`
   - Deployment Target: `iOS 13.0` or higher

3. **Signing & Capabilities:**
   - Click "+ Capability" and add:
     - Push Notifications
     - Background Modes (Remote notifications, Location updates)
     - Associated Domains (for deep linking)
   
   - Team: Select your Apple Developer Team
   - Signing Certificate: Automatic or Manual
   
4. **Info.plist Permissions (Already configured):**
   - Camera usage description
   - Photo library usage description
   - Location when in use
   - Location always
   - Face ID usage description
   - Bluetooth usage description

### Step 3: Configure App Icons

1. **Generate Icons:**
   - Use: https://appicon.co/
   - Upload: 1024x1024px icon
   - Download iOS icon set

2. **Add to Xcode:**
   - Open `ios/App/App/Assets.xcassets/AppIcon.appiconset/`
   - Drag all icons into Xcode

### Step 4: Configure Splash Screen

1. **Create Launch Screen:**
   - Open `ios/App/App/Assets.xcassets/Splash.imageset/`
   - Add splash images (1x, 2x, 3x)
   - Recommended: 2048x2048px PNG

### Step 5: Test on Simulator

```bash
# Run on iOS simulator
npx cap run ios

# Or in Xcode, click the Play button
```

### Step 6: Test on Physical Device

1. Connect iPhone via USB
2. In Xcode:
   - Select your device from device list
   - Click Play button
3. First time: Trust developer certificate on device
   - Settings > General > VPN & Device Management

---

## 🤖 ANDROID SETUP

### Step 1: Add Android Platform

```bash
# Add Android platform
npx cap add android

# Sync web assets to Android
npx cap sync android
```

### Step 2: Configure Android Studio

```bash
# Open Android Studio
npx cap open android
```

In Android Studio:

1. **Wait for Gradle sync to complete**

2. **Open `android/app/build.gradle`:**
   - Verify `applicationId "com.farmconnect.app"`
   - Verify `versionCode 1`
   - Verify `versionName "6.0.0"`

3. **Configure Google Services (for Firebase):**
   - Download `google-services.json` from Firebase Console
   - Place in `android/app/` directory

4. **Update `AndroidManifest.xml` (Already configured):**
   - Permissions
   - Services
   - Deep links

### Step 3: Configure App Icons

1. **Generate Icons:**
   - Use: https://appicon.co/
   - Upload: 1024x1024px icon
   - Download Android icon set

2. **Add to Project:**
   - Copy to `android/app/src/main/res/`
   - Replace existing mipmap folders

### Step 4: Configure Splash Screen

1. **Create Splash Image:**
   - Create `splash.png` (2732x2732px)
   - Place in `android/app/src/main/res/drawable/`

2. **Update Splash Configuration:**
   - Edit `android/app/src/main/res/values/styles.xml`
   - Customize splash screen styling

### Step 5: Test on Emulator

```bash
# Run on Android emulator
npx cap run android

# Or in Android Studio, click the Run button
```

### Step 6: Test on Physical Device

1. Enable Developer Mode on Android device:
   - Settings > About Phone
   - Tap "Build Number" 7 times

2. Enable USB Debugging:
   - Settings > Developer Options
   - Enable "USB Debugging"

3. Connect device via USB

4. In Android Studio:
   - Select your device from device list
   - Click Run button

---

## 🏗️ BUILDING FOR PRODUCTION

### iOS Production Build

#### Step 1: Archive the App

1. In Xcode:
   - Select "Any iOS Device (arm64)" from device list
   - Product > Archive
   - Wait for build to complete

#### Step 2: Prepare for Distribution

1. In Organizer window:
   - Select your archive
   - Click "Distribute App"
   - Choose "App Store Connect"
   - Select options:
     - Upload
     - App Store Connect distribution
     - Automatically manage signing
   - Click "Upload"

#### Step 3: App Store Connect

1. Go to: https://appstoreconnect.apple.com/
2. Create new app
3. Fill in all metadata
4. Upload screenshots
5. Submit for review

### Android Production Build

#### Step 1: Generate Signing Key

```bash
# Create keystore
keytool -genkey -v -keystore farmconnect-release.keystore -alias farmconnect -keyalg RSA -keysize 2048 -validity 10000

# Save keystore securely!
# You'll need:
# - Keystore file
# - Keystore password
# - Key alias
# - Key password
```

#### Step 2: Configure Signing

1. Create `android/key.properties`:

```properties
storePassword=YOUR_KEYSTORE_PASSWORD
keyPassword=YOUR_KEY_PASSWORD
keyAlias=farmconnect
storeFile=../farmconnect-release.keystore
```

2. Update `android/app/build.gradle`:

```gradle
android {
    ...
    signingConfigs {
        release {
            storeFile file(keystoreProperties['storeFile'])
            storePassword keystoreProperties['storePassword']
            keyAlias keystoreProperties['keyAlias']
            keyPassword keystoreProperties['keyPassword']
        }
    }
    buildTypes {
        release {
            signingConfig signingConfigs.release
            minifyEnabled true
            shrinkResources true
            proguardFiles getDefaultProguardFile('proguard-android-optimize.txt'), 'proguard-rules.pro'
        }
    }
}
```

#### Step 3: Build Release APK/AAB

```bash
# Build release bundle (AAB - recommended)
cd android
./gradlew bundleRelease

# Output: android/app/build/outputs/bundle/release/app-release.aab

# Or build APK
./gradlew assembleRelease

# Output: android/app/build/outputs/apk/release/app-release.apk
```

#### Step 4: Upload to Play Console

1. Go to: https://play.google.com/console/
2. Create new app
3. Fill in all metadata
4. Upload screenshots
5. Upload AAB file
6. Submit for review

---

## 📱 APP STORE SUBMISSION CHECKLIST

### iOS App Store

**Metadata:**
- [ ] App name (30 characters max)
- [ ] Subtitle (30 characters max)
- [ ] Description (4000 characters max)
- [ ] Keywords (100 characters max)
- [ ] Support URL
- [ ] Marketing URL
- [ ] Privacy Policy URL

**Screenshots (Required):**
- [ ] 6.7" Display (1290 x 2796 pixels) - iPhone 15 Pro Max
- [ ] 6.5" Display (1284 x 2778 pixels) - iPhone 14 Plus
- [ ] 5.5" Display (1242 x 2208 pixels) - iPhone 8 Plus
- [ ] iPad Pro (2048 x 2732 pixels)

**App Preview Videos (Optional):**
- [ ] Up to 3 videos per device size

**App Information:**
- [ ] Category (Primary & Secondary)
- [ ] Age Rating
- [ ] Copyright
- [ ] Trade Representative Contact Information

**Pricing:**
- [ ] Price tier or free
- [ ] Availability in countries

**App Review Information:**
- [ ] Contact information
- [ ] Demo account credentials (if login required)
- [ ] Notes for reviewer

### Google Play Store

**Metadata:**
- [ ] App name (50 characters max)
- [ ] Short description (80 characters max)
- [ ] Full description (4000 characters max)
- [ ] App category
- [ ] Content rating questionnaire
- [ ] Privacy Policy URL

**Graphics:**
- [ ] App icon (512 x 512 px PNG)
- [ ] Feature graphic (1024 x 500 px JPG/PNG)
- [ ] Screenshots:
  - [ ] Phone: 2-8 screenshots (16:9 or 9:16)
  - [ ] 7-inch tablet: 2-8 screenshots
  - [ ] 10-inch tablet: 2-8 screenshots

**Store Listing:**
- [ ] Application type (App or Game)
- [ ] Category
- [ ] Tags
- [ ] Email address
- [ ] Phone number (optional)
- [ ] Website (optional)

**Pricing & Distribution:**
- [ ] Free or paid
- [ ] Countries
- [ ] Primarily child-directed?
- [ ] Contains ads?
- [ ] In-app purchases?

**Content Rating:**
- [ ] Complete questionnaire
- [ ] Get rating certificate

**App Releases:**
- [ ] Production track
- [ ] Upload AAB file
- [ ] Release notes

---

## 🔍 TESTING CHECKLIST

### Pre-Submission Testing

**Functionality:**
- [ ] All features work on iOS
- [ ] All features work on Android
- [ ] Camera works
- [ ] Location services work
- [ ] Push notifications work
- [ ] Deep links work
- [ ] Payment processing works
- [ ] Offline functionality works

**UI/UX:**
- [ ] All screens render correctly
- [ ] Navigation works smoothly
- [ ] Forms validate properly
- [ ] Loading states show correctly
- [ ] Error messages display properly
- [ ] App doesn't crash

**Performance:**
- [ ] App launches quickly (< 2 seconds)
- [ ] Smooth scrolling
- [ ] No memory leaks
- [ ] Battery usage is reasonable
- [ ] Network calls are optimized

**Compatibility:**
- [ ] iOS 13.0+ devices
- [ ] Android 7.0+ devices
- [ ] Different screen sizes
- [ ] Portrait and landscape modes
- [ ] Light and dark modes

---

## 🐛 TROUBLESHOOTING

### Common iOS Issues

**Issue: "No signing certificate"**
```bash
Solution:
1. Open Xcode
2. Preferences > Accounts
3. Add your Apple ID
4. Download Manual Profiles
5. Project > Signing & Capabilities
6. Select your team
```

**Issue: "Provisioning profile doesn't include device"**
```bash
Solution:
1. Go to developer.apple.com
2. Certificates, Identifiers & Profiles
3. Devices > Register new device
4. Add device UDID
5. Update provisioning profile
```

**Issue: "Build fails with pods error"**
```bash
Solution:
cd ios/App
pod install
pod update
```

### Common Android Issues

**Issue: "SDK location not found"**
```bash
Solution:
Create android/local.properties:
sdk.dir=/Users/YOUR_USER/Library/Android/sdk
```

**Issue: "Gradle build failed"**
```bash
Solution:
cd android
./gradlew clean
./gradlew build --refresh-dependencies
```

**Issue: "App not installing on device"**
```bash
Solution:
1. Enable Developer Mode
2. Enable USB Debugging
3. Trust computer on device
4. Check ADB connection: adb devices
```

### Web Build Issues

**Issue: "Build fails"**
```bash
Solution:
npm run clean
rm -rf .next node_modules
npm install
npm run build:mobile
```

**Issue: "Assets not loading"**
```bash
Solution:
1. Check next.config.js has output: 'export'
2. Verify images.unoptimized = true
3. Use relative paths for assets
```

---

## 📚 ADDITIONAL RESOURCES

### Documentation
- Capacitor Docs: https://capacitorjs.com/docs
- iOS Human Interface Guidelines: https://developer.apple.com/design/
- Android Material Design: https://material.io/design

### Tools
- App Icon Generator: https://appicon.co/
- Screenshot Designer: https://www.screely.com/
- App Preview Videos: https://www.applaunchpad.com/

### Support
- Capacitor Community: https://ionic.io/community
- Stack Overflow: Tag [capacitor], [ios], [android]

---

## 🎉 SUCCESS!

Once your apps are approved:

1. **iOS App Store:**
   - Average review time: 24-48 hours
   - Check status in App Store Connect

2. **Google Play Store:**
   - Average review time: 3-7 days
   - Check status in Play Console

**Congratulations! Your FarmConnect app is now live! 🌾**

---

**Need Help?**
- Email: dev@farmconnect.app
- Documentation: https://docs.farmconnect.app
- Community: https://community.farmconnect.app

---

**Version:** 6.0.0  
**Last Updated:** October 16, 2025  
**Status:** Production Ready ✅
