/*
 * File:            SigmoidLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.scalar;

import gov.sandia.cognition.math.AbstractDifferentiableUnivariateScalarFunction;

/**
 * Implementation of an exponential function. It is just f(x) = e^x.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class ExponentialFunction
    extends AbstractDifferentiableUnivariateScalarFunction
{
    /** An instance of this class. */
    public static final ExponentialFunction INSTANCE = new ExponentialFunction();
    
    /**
     * Creates a new {@link ExponentialFunction}.
     */
    public ExponentialFunction()
    {
        super();
    }

    @Override
    public double evaluate(
        final double input)
    {
        return Math.exp(input);
    }

    @Override
    public double differentiate(
        final double input)
    {
        return Math.exp(input);
    }

    @Override
    public String toString()
    {
        return "e^x";
    }
    
}
