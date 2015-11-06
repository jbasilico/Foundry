/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.statistics.distribution;

import gov.sandia.cognition.collection.AbstractScalarMap;
import gov.sandia.cognition.math.LogMath;
import gov.sandia.cognition.math.UnsignedLogNumber;
import gov.sandia.cognition.math.matrix.InfiniteVector;
import gov.sandia.cognition.statistics.AbstractDataDistribution;
import gov.sandia.cognition.statistics.DataDistribution;
import gov.sandia.cognition.statistics.DistributionEstimator;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Map;
import java.util.Random;
import java.util.Set;

/**
 *
 * @author justin
 */
public class LogDataDistribution<KeyType>
    extends AbstractScalarMap<KeyType, UnsignedLogNumber>
    implements DataDistribution<KeyType>
{

    protected UnsignedLogNumber total;

    public LogDataDistribution(
        final Map<KeyType, UnsignedLogNumber> map)
    {
        super(map);
    }
    
    @Override
    public LogDataDistribution<KeyType> clone()
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }
    
    @Override
    public double get(
        final KeyType key)
    {
        final UnsignedLogNumber value = this.map.get(key);
        return (value == null ? 0.0 : value.doubleValue());
    }
    
    public double getLog(
        final KeyType key)
    {
        final UnsignedLogNumber value = this.map.get(key);
        return (value == null ? LogMath.LOG_0 : value.getLogValue());
    }

    @Override
    public void set(
        final KeyType key,
        final double value)
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public Set<? extends Entry<KeyType>> entrySet()
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }


    @Override
    public InfiniteVector<KeyType> toInfiniteVector()
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public void fromInfiniteVector(
        InfiniteVector<? extends KeyType> vector)
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public double getEntropy()
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public double getFraction(
        final KeyType key)
    {
        return Math.exp(this.getLogFraction(key));
    }

    @Override
    public double getLogFraction(
        final KeyType key)
    {
        return Math.exp(this.getLog(key) - this.getLogTotal());
    }

    @Override
    public double getTotal()
    {
        return this.total.doubleValue();
    }
    
    public double getLogTotal()
    {
        return this.total.getLogValue();
    }

    @Override
    public DistributionEstimator<KeyType, ? extends DataDistribution<KeyType>> getEstimator()
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public PMF<KeyType> getProbabilityFunction()
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public Set<? extends KeyType> getDomain()
    {
        return this.map.keySet();
    }

    @Override
    public int getDomainSize()
    {
        return this.map.size();
    }

    @Override
    public KeyType sample(
        final Random random)
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public ArrayList<KeyType> sample(Random random,
        int numSamples)
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }

    @Override
    public void sampleInto(Random random,
        int sampleCount,
        Collection<? super KeyType> output)
    {
        throw new UnsupportedOperationException("Not supported yet."); //To change body of generated methods, choose Tools | Templates.
    }


    
}
