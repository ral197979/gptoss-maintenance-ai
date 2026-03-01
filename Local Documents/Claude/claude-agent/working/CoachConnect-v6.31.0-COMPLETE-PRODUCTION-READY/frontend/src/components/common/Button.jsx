import React from 'react';

const Button = ({ children, variant = 'primary', loading = false, disabled = false, className = '', ...props }) => {
  const variants = {
    primary: 'btn-primary',
    secondary: 'btn-secondary',
    success: 'btn-success',
    danger: 'btn-danger',
  };
  return <button className={`btn ${variants[variant]} ${className} ${(disabled || loading) && 'opacity-50 cursor-not-allowed'}`} disabled={disabled || loading} {...props}>{loading && <span className="spinner-border spinner-border-sm mr-2"></span>}{children}</button>;
};

export default Button;
