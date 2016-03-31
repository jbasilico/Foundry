/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.learning.function.loss;

import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.util.AbstractCloneableSerializable;

/**
 *
 * @author justin
 */
public class LogitLoss
    extends AbstractCloneableSerializable
    implements RegressionLossFunction
{

// TODO: Make sure this is the proper name for this class.
    
    
    public LogitLoss()
    {
        super();
    }

    @Override
    public double evaluate(
        final double prediction,
        final double actual)
    {
        return -Math.log(prediction * actual);
    }

    @Override
    public double differentiate(
        final double prediction,
        final double actual)
    {
        return (SigmoidFunction.logistic(prediction * actual) - 1.0) * actual;
    }
    
}
