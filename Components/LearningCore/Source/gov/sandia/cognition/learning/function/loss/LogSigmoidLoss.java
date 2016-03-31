/*
 * File:            LogSigmoidLoss.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2016 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 * Implements the log sigmoid loss function for binary categorization. It is
 * defined as l(z, y) = -log(1/(1 + e^(-zy))). Here y is expected to be +1 or -1
 * for positive and negative classes.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
@PublicationReference(
    title="Factorization Machines with libFM",
    author="Steffen Rendle",
    year=2012,
    type=PublicationType.Journal,
    publication="ACM Transactions on Intelligent Systems Technology",
    url="http://www.csie.ntu.edu.tw/~b97053/paper/Factorization%20Machines%20with%20libFM.pdf")
public class LogSigmoidLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction, BinaryCategorizationLossFunction
{
    
    /** A singleton instance of this class. */
    private static final LogSigmoidLoss INSTANCE = new LogSigmoidLoss();
    
    /**
     * Creates a new {@link LogSigmoidLoss}.
     */
    public LogSigmoidLoss()
    {
        super();
    }

    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return -Math.log(SigmoidFunction.logistic(prediction * actual));
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        return -actual / (1.0 + Math.exp(prediction * actual));
        // Equivalently: actual * (SigmoidFunction.logistic(prediction * actual) - 1.0)
    }
    
    @Override
    public double evaluate(
        final double prediction,
        final boolean actual)
    {
        return this.evaluate(prediction, actual ? 1.0 : -1.0);
    }

    @Override
    public double differentiate(
        final double prediction,
        final boolean actual)
    {
        return this.differentiate(prediction, actual ? 1.0 : -1.0);
    }
    
    /**
     * Gets the instance of this class.
     * 
     * @return 
     *      An instance of this class.
     */
    public static LogSigmoidLoss getInstance()
    {
        return INSTANCE;
    }
}
