import { render, screen, fireEvent } from '@testing-library/react';
import LoginForm from '../../components/auth/LoginForm';

describe('LoginForm', () => {
  test('renders login form', () => {
    render(<LoginForm />);
    expect(screen.getByLabelText(/email/i)).toBeInTheDocument();
  });
});
