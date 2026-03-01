/**
 * Google Calendar Integration - CoachConnect v5.6.0
 * OAuth flow, event CRUD, bidirectional sync
 */

class GoogleCalendarAPI {
  constructor() {
    this.clientId = process.env.REACT_APP_GOOGLE_CLIENT_ID;
    this.apiKey = process.env.REACT_APP_GOOGLE_API_KEY;
    this.scopes = 'https://www.googleapis.com/auth/calendar';
    this.discoveryDocs = ['https://www.googleapis.com/discovery/v1/apis/calendar/v3/rest'];
    this.isInitialized = false;
    this.isSignedIn = false;
  }

  // Initialize Google API client
  async init() {
    return new Promise((resolve, reject) => {
      if (this.isInitialized) {
        resolve();
        return;
      }

      // Load the Google API client
      window.gapi.load('client:auth2', async () => {
        try {
          await window.gapi.client.init({
            apiKey: this.apiKey,
            clientId: this.clientId,
            discoveryDocs: this.discoveryDocs,
            scope: this.scopes
          });

          this.isInitialized = true;
          this.isSignedIn = window.gapi.auth2.getAuthInstance().isSignedIn.get();
          
          // Listen for sign-in state changes
          window.gapi.auth2.getAuthInstance().isSignedIn.listen((signedIn) => {
            this.isSignedIn = signedIn;
          });

          resolve();
        } catch (error) {
          console.error('Error initializing Google Calendar API:', error);
          reject(error);
        }
      });
    });
  }

  // Sign in to Google
  async signIn() {
    if (!this.isInitialized) {
      await this.init();
    }

    try {
      await window.gapi.auth2.getAuthInstance().signIn();
      this.isSignedIn = true;
      return true;
    } catch (error) {
      console.error('Error signing in:', error);
      return false;
    }
  }

  // Sign out
  async signOut() {
    if (!this.isInitialized) {
      return;
    }

    try {
      await window.gapi.auth2.getAuthInstance().signOut();
      this.isSignedIn = false;
    } catch (error) {
      console.error('Error signing out:', error);
    }
  }

  // Get list of calendars
  async getCalendarList() {
    if (!this.isSignedIn) {
      throw new Error('Not signed in to Google Calendar');
    }

    try {
      const response = await window.gapi.client.calendar.calendarList.list();
      return response.result.items || [];
    } catch (error) {
      console.error('Error fetching calendars:', error);
      throw error;
    }
  }

  // Create calendar event
  async createEvent(calendarId = 'primary', event) {
    if (!this.isSignedIn) {
      throw new Error('Not signed in to Google Calendar');
    }

    try {
      const response = await window.gapi.client.calendar.events.insert({
        calendarId: calendarId,
        resource: event
      });
      return response.result;
    } catch (error) {
      console.error('Error creating event:', error);
      throw error;
    }
  }

  // Update calendar event
  async updateEvent(calendarId = 'primary', eventId, event) {
    if (!this.isSignedIn) {
      throw new Error('Not signed in to Google Calendar');
    }

    try {
      const response = await window.gapi.client.calendar.events.update({
        calendarId: calendarId,
        eventId: eventId,
        resource: event
      });
      return response.result;
    } catch (error) {
      console.error('Error updating event:', error);
      throw error;
    }
  }

  // Delete calendar event
  async deleteEvent(calendarId = 'primary', eventId) {
    if (!this.isSignedIn) {
      throw new Error('Not signed in to Google Calendar');
    }

    try {
      await window.gapi.client.calendar.events.delete({
        calendarId: calendarId,
        eventId: eventId
      });
      return true;
    } catch (error) {
      console.error('Error deleting event:', error);
      throw error;
    }
  }

  // List events in date range
  async listEvents(calendarId = 'primary', timeMin, timeMax, maxResults = 50) {
    if (!this.isSignedIn) {
      throw new Error('Not signed in to Google Calendar');
    }

    try {
      const response = await window.gapi.client.calendar.events.list({
        calendarId: calendarId,
        timeMin: timeMin,
        timeMax: timeMax,
        showDeleted: false,
        singleEvents: true,
        maxResults: maxResults,
        orderBy: 'startTime'
      });
      return response.result.items || [];
    } catch (error) {
      console.error('Error listing events:', error);
      throw error;
    }
  }

  // Convert CoachConnect booking to Google Calendar event
  bookingToEvent(booking) {
    return {
      summary: `Coaching Session - ${booking.coach_name}`,
      description: booking.notes || 'CoachConnect coaching session',
      start: {
        dateTime: booking.start_time,
        timeZone: booking.timezone || 'UTC'
      },
      end: {
        dateTime: booking.end_time,
        timeZone: booking.timezone || 'UTC'
      },
      reminders: {
        useDefault: false,
        overrides: [
          { method: 'email', minutes: 24 * 60 }, // 1 day before
          { method: 'popup', minutes: 30 } // 30 minutes before
        ]
      },
      extendedProperties: {
        private: {
          coachconnect_booking_id: booking.id.toString(),
          coachconnect_type: 'coaching_session'
        }
      }
    };
  }

  // Sync CoachConnect booking to Google Calendar
  async syncBooking(booking, calendarId = 'primary') {
    const event = this.bookingToEvent(booking);
    
    // Check if event already exists
    if (booking.google_event_id) {
      // Update existing event
      return await this.updateEvent(calendarId, booking.google_event_id, event);
    } else {
      // Create new event
      const createdEvent = await this.createEvent(calendarId, event);
      return createdEvent;
    }
  }

  // Remove booking from Google Calendar
  async unsyncBooking(booking, calendarId = 'primary') {
    if (booking.google_event_id) {
      await this.deleteEvent(calendarId, booking.google_event_id);
      return true;
    }
    return false;
  }

  // Batch sync multiple bookings
  async batchSyncBookings(bookings, calendarId = 'primary') {
    const results = {
      synced: [],
      failed: []
    };

    for (const booking of bookings) {
      try {
        const event = await this.syncBooking(booking, calendarId);
        results.synced.push({ booking, event });
      } catch (error) {
        console.error(`Failed to sync booking ${booking.id}:`, error);
        results.failed.push({ booking, error });
      }
    }

    return results;
  }

  // Get events created by CoachConnect
  async getCoachConnectEvents(calendarId = 'primary', timeMin, timeMax) {
    const events = await this.listEvents(calendarId, timeMin, timeMax, 2500);
    
    // Filter events created by CoachConnect
    return events.filter(event => {
      const props = event.extendedProperties?.private;
      return props?.coachconnect_type === 'coaching_session';
    });
  }
}

// Export singleton instance
export const googleCalendar = new GoogleCalendarAPI();
export default GoogleCalendarAPI;
