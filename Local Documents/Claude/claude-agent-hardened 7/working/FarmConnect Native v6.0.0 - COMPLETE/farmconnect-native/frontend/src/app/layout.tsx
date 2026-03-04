import type { Metadata } from 'next'
import { Plus_Jakarta_Sans } from 'next/font/google'
import '../styles/globals.css'
import Header from '@/components/layout/Header'
import CartDrawer from '@/components/cart/CartDrawer'

const plusJakarta = Plus_Jakarta_Sans({ 
  subsets: ['latin'],
  weight: ['200', '300', '400', '500', '600', '700', '800'],
  variable: '--font-plus-jakarta'
})

export const metadata: Metadata = {
  title: 'FarmConnect - Your Local Harvest, Delivered',
  description: 'Connect with local farmers and discover fresh produce. Professional farm-to-market platform.',
  keywords: ['farm', 'fresh produce', 'local farmers', 'agriculture', 'e-commerce'],
  authors: [{ name: 'FarmConnect Team' }],
  themeColor: '#16a34a',
  viewport: 'width=device-width, initial-scale=1, maximum-scale=5',
  manifest: '/manifest.json',
  icons: {
    icon: '/icon.png',
    apple: '/apple-icon.png'
  }
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en" className={plusJakarta.variable}>
      <body className={plusJakarta.className}>
        <div className="app-container min-h-screen">
          <Header />
          <main>{children}</main>
          <CartDrawer />
        </div>
      </body>
    </html>
  )
}
