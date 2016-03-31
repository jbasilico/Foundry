/*
 * File:            AbsoluteErrorLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the loss function for absolute error. It is used as an objective
 * in regression problems. It is defined as: l(z, y) = |z - y|.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class AbsoluteErrorLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction
{

    /** A singleton instance of this class. */
    private static final AbsoluteErrorLoss INSTANCE = new AbsoluteErrorLoss();
    
    /**
     * Creates a new {@link AbsoluteErrorLoss}.
     */
    public AbsoluteErrorLoss()
    {
        super();
    }
    

    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return Math.abs(prediction - actual);
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        final double difference = prediction - actual;
        
        if (difference < 0.0)
        {
            return -1.0;
        }
        else if (difference > 0.0)
        {
            return 1.0;
        }
        else
        {
            return 0.0;
        }
            
    }
    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static AbsoluteErrorLoss getInstance()
    {
        return INSTANCE;
    }
    
}
